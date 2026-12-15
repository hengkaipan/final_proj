"""Refit one archived training recipe on its recorded flight split."""
import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    models = json.loads((ROOT / "checkpoints/catalog.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[k for k, v in models.items() if v["training_recipe"]])
    parser.add_argument("--out", required=True, type=Path, help="New run directory")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--workers", type=int, help="Override the recorded loader worker count")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved training command")
    args = parser.parse_args()
    model = models[args.model]
    recipe = model["training_recipe"]
    manifest = ROOT / model["quality_manifest"]
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != model["quality_manifest_sha256"]:
        parser.error(f"Recorded frame audit differs from {manifest}")
    data = ROOT / "data" / model["dataset"]
    if model["dataset"] == "joint":
        data = data / "data"
    command = [
        sys.executable, "-m", "crazyflie_il.train_policy", "--data", str(data), "--out", str(args.out.resolve()),
        "--quality-manifest", str(manifest), "--policy", recipe["policy"], "--device", args.device,
        "--epochs", str(recipe["epochs"]), "--batch-size", str(recipe["batch_size"]),
        "--lr", str(recipe["lr"]), "--seed", str(recipe["seed"]),
        "--workers", str(recipe["workers"] if args.workers is None else args.workers),
    ]
    if model["validation_trials"]:
        command.extend(["--train-trials", *map(str, model["training_trials"]),
                        "--val-trials", *map(str, model["validation_trials"])])
    else:
        command.append("--all-trials")
    if recipe["no_augment"]:
        command.append("--no-augment")
    else:
        command.extend(["--augmentation", recipe["augmentation"]])
    if recipe["balance_steering"]:
        command.append("--balance-steering")
    if recipe["source_balanced"]:
        command.extend(["--sampling-groups", str(ROOT / "manifests/joint/split.json")])
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
