"""Train a camera-only behavior cloning classifier or conditional flow on whole-flight splits."""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from crazyflie_il.dataloader import DEFAULT_DATA_DIR, create_dataloaders, mean_forward_distance, split_trials
from crazyflie_il.policy import FlowPolicy, make_policy
from crazyflie_il.camera_augmentation import AUGMENTATION_PROFILES


def steering_weights(dataset, sampling_weights=None):
    """Inverse-square-root weights for pilot left, straight and right commands."""
    directions = np.sign(dataset.all_actions()[:, 1]).astype(int)
    masses = np.ones(len(directions)) if sampling_weights is None else np.asarray(sampling_weights, dtype=float)
    if dataset.augment:
        directions = np.concatenate((directions, -directions))
        masses = np.tile(masses, 2)
    counts = np.bincount(directions + 1, weights=masses, minlength=3)
    weights = np.ones(3)
    weights[counts > 0] = 1. / np.sqrt(counts[counts > 0])
    weights /= np.average(weights, weights=counts)
    indices = np.sign(np.asarray(dataset.action_set)[:, 1]).astype(int) + 1
    return torch.tensor(weights[indices], dtype=torch.float32)


def run_epoch(model, loader, device, optimizer=None, class_weights=None):
    training = optimizer is not None
    model.train(training)
    classes = len(loader.dataset.action_set) + int(loader.dataset.allow_unseen_actions)
    confusion = torch.zeros(classes, classes, dtype=torch.long)
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            images = batch["observation"].to(device)
            labels = batch["action_class"].to(device)
            if training and isinstance(model, FlowPolicy):
                context = model.encoder(images)
                loss = model.matching_loss(context, batch["action"].to(device))
                with torch.no_grad():
                    logits = model.command_scores(context.detach())
            else:
                logits = model(images)
                if loader.dataset.allow_unseen_actions:
                    log_probs = nn.functional.log_softmax(logits, dim=1)
                    loss = nn.functional.nll_loss(nn.functional.pad(log_probs, (0, 1), value=-20.), labels)
                elif training and class_weights is not None:
                    per_frame = nn.functional.cross_entropy(logits, labels, reduction="none")
                    loss = (class_weights[labels] * per_frame).mean()
                else:
                    loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss. Check this run's inputs and learning rate.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            indices = batch["action_class"] * classes + logits.detach().argmax(1).cpu()
            confusion += torch.bincount(indices, minlength=classes ** 2).reshape(classes, classes)
    counts = confusion.sum(1)
    supported = counts > 0
    recall = confusion.diag()[supported] / counts[supported]
    samples = counts.sum().item()
    accuracy = confusion.diag().sum().item() / samples
    return total_loss / samples, accuracy, recall.mean().item(), confusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"), help="New output directory")
    parser.add_argument("--quality-manifest", type=Path, help="Frame exclusions from audit_demos.py")
    parser.add_argument("--policy", choices=["classifier", "spatial", "flow", "resnet18"], default="classifier")
    parser.add_argument("--balance-steering", action="store_true",
                        help="Weight left, straight and right training commands by inverse square-root frequency")
    parser.add_argument("--sampling-groups", type=Path, help="Joint split JSON for equal source and flight sampling")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, help="Fix the flight split when repeating a training seed")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--train-trials", nargs="+", type=int, help="Explicit training IDs for a group holdout")
    parser.add_argument("--val-trials", nargs="+", type=int, help="Checkpoint-selection IDs for a group holdout")
    parser.add_argument("--all-trials", action="store_true",
                        help="Fit every trial for a fixed epoch count and write final.pt")
    parser.add_argument("--workers", type=int, default=0)
    augmentation = parser.add_mutually_exclusive_group()
    augmentation.add_argument("--no-augment", action="store_true")
    augmentation.add_argument("--augmentation", choices=AUGMENTATION_PROFILES, default="standard")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = parser.parse_args()
    if args.balance_steering and args.policy == "flow":
        parser.error("--balance-steering applies to the classifier loss")
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or not (0 < args.lr < float("inf")):
        parser.error("epochs, batch size, and lr must be positive; workers must be nonnegative")
    if not args.data.is_dir():
        parser.error(f"No dataset at {args.data}. Pass --data pointing to a folder of trial_XX demos.")
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new run directory with --out.")
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    split_seed = args.seed if args.split_seed is None else args.split_seed
    if (args.train_trials is None) != (args.val_trials is None):
        parser.error("Pass --train-trials and --val-trials together")
    if args.all_trials and args.train_trials is not None:
        parser.error("--all-trials cannot be combined with explicit trial splits")
    if args.all_trials:
        train_ids, val_ids = None, None
    elif args.train_trials is None:
        train_ids, val_ids = split_trials(args.data, args.val_fraction, split_seed)
    else:
        train_ids, val_ids = args.train_trials, args.val_trials
    groups = None
    if args.sampling_groups:
        groups = {int(i): row["source"] for i, row in json.loads(args.sampling_groups.read_bytes())["sources"].items()}
    train, val = create_dataloaders(args.data, train_ids, val_ids, batch_size=args.batch_size,
                                    num_workers=args.workers, augment_train=not args.no_augment,
                                    quality_manifest=args.quality_manifest, augmentation_profile=args.augmentation,
                                    sampling_groups=groups, all_trials=args.all_trials)
    train_ids = [trial["trial_number"] for trial in train.dataset.trials]
    val_ids = [] if val is None else [trial["trial_number"] for trial in val.dataset.trials]
    stats = train.dataset.get_stats()
    goal_distance = mean_forward_distance(args.data, train_ids)
    model = make_policy(args.policy, stats["action_set"], imagenet=(args.policy == "resnet18")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    class_weights = (steering_weights(train.dataset, getattr(train.sampler, "weights", None)).to(device)
                     if args.balance_steering else None)
    manifest_hash = hashlib.sha256(args.quality_manifest.read_bytes()).hexdigest() if args.quality_manifest else None
    validation_size = 0 if val is None else len(val.dataset)
    print(f"Training on {device}, {len(train.dataset)} train frames, {validation_size} validation frames")
    args.out.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["imagenet"] = args.policy == "resnet18"
    target = args.out / ("final.pt" if val is None else "best.pt")
    best = math.inf
    with (args.out / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["epoch", "train_loss", "train_accuracy"]
        if val is not None:
            header.extend(["val_loss", "val_accuracy", "val_macro_recall"])
        writer.writerow(header)
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc, _, _ = run_epoch(model, train, device, optimizer, class_weights)
            row = [epoch, train_loss, train_acc]
            message = f"{epoch:3d}  train loss {train_loss:.4f}"
            validation = {}
            save = epoch == args.epochs
            if val is not None:
                val_loss, val_acc, macro, confusion = run_epoch(model, val, device)
                row.extend([val_loss, val_acc, macro])
                message += f"  val loss {val_loss:.4f}  val accuracy {val_acc:.1%}  macro recall {macro:.1%}"
                save = val_loss < best
                best = min(best, val_loss)
                validation = {"val_confusion": confusion, "val_loss": val_loss}
            writer.writerow(row)
            f.flush()
            print(message, flush=True)
            if save:
                checkpoint = {
                    "model": model.state_dict(), "stats": stats, "epoch": epoch, "policy_type": args.policy,
                    "train_trials": train_ids, "val_trials": val_ids, "goal_distance_m": goal_distance,
                    "quality_manifest_sha256": manifest_hash, "independent_validation": val is not None,
                    "class_weights": class_weights.cpu() if class_weights is not None else None,
                    "config": config, **validation,
                }
                temp = target.with_suffix(".pt.tmp")
                torch.save(checkpoint, temp)
                temp.replace(target)
    if val is not None:
        print(f"Lowest validation loss {best:.4f}")
    print(f"Checkpoint: {target}")


if __name__ == "__main__":
    main()
