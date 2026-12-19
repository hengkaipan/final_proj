"""Compare saved policies on audited whole flights, including unseen pilot commands."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from crazyflie_il.camera_augmentation import appearance_views
from crazyflie_il.dataloader import CrazyflieILDataset, IMAGENET_MEAN, IMAGENET_STD
from crazyflie_il.policy import load_policy, mirror_permutation


def key(action):
    return tuple(round(float(v), 3) for v in action)


def summarize(confusion, actions):
    support = confusion.sum(axis=1)
    total = int(support.sum())
    present = support > 0
    recall = confusion.diagonal()[present] / support[present]
    signed = np.sign(actions[:, 1])
    turning = signed != 0
    turns = support[turning].sum()
    nonturns = support[~turning].sum()
    lateral_error = np.abs(actions[:, None, 1] - actions[None, :, 1])
    return {'frames': total, 'accuracy': float(confusion.trace() / total),
            'macro_recall': float(recall.mean()),
            'per_action_recall': [float(confusion[i, i] / s) if s else None for i, s in enumerate(support)],
            'turn_direction_accuracy': float((confusion * turning[:, None] *
                                              (signed[:, None] == signed[None, :])).sum() / turns) if turns else None,
            'lateral_on_nonlateral': float(confusion[~turning][:, turning].sum() / nonturns) if nonturns else None,
            'lateral_mae_m_s': float((confusion * lateral_error).sum() / total),
            'confusion': confusion.tolist()}


class EvaluationViews:
    """Resize once. Compare every modified frame with its own clean counterpart."""
    def __init__(self, size, include_mixed=False):
        self.resize = transforms.Compose([transforms.ToPILImage(), transforms.Resize(size)])
        self.include_mixed = include_mixed
        self.normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __call__(self, image):
        rgb = np.array(self.resize(image))
        views = appearance_views(rgb, self.include_mixed)
        views_changed = {}
        for name, candidate in views.items():
            delta = np.abs(candidate.astype(np.int16) - rgb).max(axis=2)
            views_changed[name] = (delta >= 12).mean() >= .005
        return {name: self.normalize(candidate) for name, candidate in views.items()}, views_changed


def score_trials(truth, pred, trial_ids, actions):
    if not len(truth):
        return None
    total = np.zeros((len(actions), len(actions)), dtype=np.int64)
    per_trial = {}
    for trial in np.unique(trial_ids):
        selected = trial_ids == trial
        confusion = np.zeros_like(total)
        np.add.at(confusion, (truth[selected], pred[selected]), 1)
        total += confusion
        per_trial[str(trial)] = summarize(confusion, actions)
    return {**summarize(total, actions), 'by_trial': per_trial,
            'mean_trial_accuracy': float(np.mean([v['accuracy'] for v in per_trial.values()]))}


def pilot_turn_windows(trials, timesteps, times, directions):
    """Find sustained new turn commands with a continuous 250 ms observation window."""
    adjacent = ((np.diff(trials) == 0) & (np.diff(timesteps) == 1)
                & (np.diff(times) > 0) & (np.diff(times) <= .12))
    windows = []
    for start in np.flatnonzero(adjacent & (directions[1:] != directions[:-1]) & (directions[1:] != 0)) + 1:
        end = start
        while end < len(adjacent) and adjacent[end] and directions[end + 1] == directions[start]:
            end += 1
            if times[end] - times[start] >= .25:
                stop = end + int(times[end] - times[start] <= .25)
                if stop - start >= 2:
                    windows.append((int(trials[start]), start, stop, directions[start]))
                break
    return windows


def turn_window_counts(windows, predictions):
    counts = {}
    for trial, start, stop, direction in windows:
        matches = predictions[start:stop] == direction
        count = counts.setdefault(str(trial), {'events': 0, 'correct_at_start': 0, 'correct_within_250ms': 0})
        count['events'] += 1
        count['correct_at_start'] += int(matches[0])
        count['correct_within_250ms'] += int(np.any(matches[:-1] & matches[1:]))
    return counts


@torch.inference_mode()
def evaluate(checkpoints, data, manifest, split, device, batch_size, suite=False, trial_numbers=None,
             include_mixed=False, compare_averages=False):
    if include_mixed and not suite:
        raise ValueError('--include-mixed-poles requires --appearance-suite')
    models, info = {}, {}
    for path in checkpoints:
        model, saved = load_policy(path)
        name = path.parent.name
        if name in models:
            raise ValueError('Checkpoint directory names must be unique')
        models[name], info[name] = model.to(device), saved
    first = next(iter(info.values()))
    for item in info.values():
        for k in ('crop_top', 'image_size', 'action_set'):
            if item['stats'][k] != first['stats'][k]:
                raise ValueError(f'Incompatible checkpoint {k}')
        if item['train_trials'] != first['train_trials'] or item['val_trials'] != first['val_trials']:
            raise ValueError('Use models trained on the same split')
    audit = json.loads(manifest.read_text())
    if audit['version'] != 1:
        raise ValueError('Unsupported audit version')
    audit_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if split != 'external' and any(s.get('quality_manifest_sha256') != audit_hash for s in info.values()):
        raise ValueError('Scoring flights from the training dataset requires its original audit manifest')
    stats = first['stats']
    if split == 'trial_holdout':
        if not trial_numbers or set(trial_numbers) & set(first['train_trials'] + first['val_trials']):
            raise ValueError('Holdout trials must be disjoint from training and checkpoint selection')
        present = {int(k.split('_')[1]) for k in audit['trials']}
        if set(trial_numbers) - present:
            raise ValueError('Unknown holdout trial ID')
    elif split in ('validation', 'training_replay'):
        if trial_numbers is not None:
            raise ValueError(f'{split} always scores the complete saved split')
        trial_numbers = first['train_trials' if split == 'training_replay' else 'val_trials']
        if not trial_numbers:
            raise ValueError('No flights in the requested split. For independent evaluation use new flights and --split external')
    elif split != 'external':
        raise ValueError(f'Unknown evaluation split: {split}')
    ds = CrazyflieILDataset(data_dir=data, trial_numbers=trial_numbers,
                            stats=stats, image_size=tuple(stats['image_size']), quality_manifest=audit,
                            allow_unseen_actions=True)
    if trial_numbers is not None and {t['trial_number'] for t in ds.trials} != set(trial_numbers):
        raise ValueError('Some requested evaluation flights are missing or empty')
    pilot = [key(a) for a in ds.all_actions()]
    model_actions = [key(a) for a in stats['action_set']]
    actions = sorted(set(pilot) | set(model_actions) | {(0.2, 0., 0., 0.)})
    table = np.array(actions)
    index = {a: i for i, a in enumerate(actions)}
    pred_ids = np.array([index[a] for a in model_actions])
    truth = np.array([index[a] for a in pilot])
    trial_ids = np.array([ds.trials[t]['trial_number'] for t, _ in ds.samples])
    entries = [ds.trials[t]['data_log'][i] for t, i in ds.samples]
    windows = pilot_turn_windows(trial_ids, np.array([e['timestep'] for e in entries]),
                                 np.array([e['timestamp'] for e in entries]), np.sign(table[truth, 1]))
    if suite:
        ds.transform = EvaluationViews(tuple(stats['image_size']), include_mixed)
    predictions, changes = {}, {}
    if compare_averages:
        permutation = mirror_permutation(model_actions).to(device)
        derived = {f'{name}_mirror' for name in models} | {'ensemble', 'ensemble_mirror'}
        if derived & models.keys():
            raise ValueError('Model names collide with an averaged candidate name')
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
        if suite:
            views, changed = batch['observation']
            for view, flags in changed.items():
                changes.setdefault(view, []).append(flags.numpy())
        else:
            views = {'clean': batch['observation']}
        for view, images in views.items():
            guesses = predictions.setdefault(view, {})
            images = images.to(device)
            if compare_averages:
                images = torch.cat((images, images.flip([-1])))
            values = {}
            for name, model in models.items():
                scores = model(images)
                if not torch.isfinite(scores).all():
                    raise ValueError(f'Non-finite scores from {name}')
                if compare_averages:
                    original, reflected = scores.softmax(-1).chunk(2)
                    values[name] = original
                    values[name + '_mirror'] = (original + reflected[:, permutation]) * .5
                else:
                    values[name] = scores
            if compare_averages:
                for suffix in ('', '_mirror'):
                    values['ensemble' + suffix] = torch.stack([values[n + suffix] for n in models]).mean(0)
            for name, scores in values.items():
                guesses.setdefault(name, []).append(pred_ids[scores.argmax(1).cpu().numpy()])
    results = {}
    clean = {name: np.concatenate(parts) for name, parts in predictions['clean'].items()}
    for view, guesses in predictions.items():
        view_results = {}
        affected = np.concatenate(changes[view]) if suite and view != 'clean' else None
        for name, parts in guesses.items():
            pred = np.concatenate(parts)
            row = score_trials(truth, pred, trial_ids, table)
            if view == 'clean':
                row['turn_onsets_by_trial'] = turn_window_counts(windows, np.sign(table[pred, 1]))
            if affected is not None:
                row['changed_frames'] = score_trials(truth[affected], pred[affected], trial_ids[affected], table)
                row['paired_clean'] = score_trials(truth[affected], clean[name][affected], trial_ids[affected], table)
                row['prediction_change_fraction'] = float((clean[name][affected] != pred[affected]).mean()) if affected.any() else None
            view_results[name] = row
        forward = np.full_like(truth, index[(.2, 0., 0., 0.)])
        view_results['always_forward'] = score_trials(truth, forward, trial_ids, table)
        results[view] = view_results
    outcome = {'split': split, 'quality_manifest_sha256': audit_hash, 'actions': actions,
               'epochs': {name: v['epoch'] for name, v in info.items()}, 'results': results['clean']}
    if suite:
        outcome['conditions'] = results
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', nargs='+', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--quality-manifest', type=Path, required=True)
    parser.add_argument('--split', choices=['validation', 'external', 'trial_holdout', 'training_replay'],
                        required=True, help='training_replay measures in-sample fit on the saved training IDs')
    parser.add_argument('--trials', type=int, nargs='+', help='Trial IDs for a disjoint holdout or external dataset')
    parser.add_argument('--appearance-suite', action='store_true', help='Score synthetic fixed pole colors, exposure and blur')
    parser.add_argument('--include-mixed-poles', action='store_true', help='Add an exploratory red/green/blue view')
    parser.add_argument('--compare-averages', action='store_true',
                        help='Also score horizontal-mirror inference and uniform member-probability ensembles')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output file')
    result = evaluate(args.checkpoints, args.data, args.quality_manifest, args.split, args.device, args.batch_size,
                      args.appearance_suite, args.trials, args.include_mixed_poles, args.compare_averages)
    with args.out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    if args.split == 'training_replay':
        print("Training replay only. These flights were used for training.")
    for name, row in sorted(result['results'].items(), key=lambda item: -item[1]['accuracy']):
        turn, extra = row['turn_direction_accuracy'], row['lateral_on_nonlateral']
        metrics = [f"{row['accuracy']:.1%} exact", f"{row['macro_recall']:.1%} macro recall"]
        if turn is not None:
            metrics.append(f"{turn:.1%} correct turns")
        if extra is not None:
            metrics.append(f"{extra:.1%} extra turns")
        print(f"{name}: " + ", ".join(metrics))


if __name__ == '__main__':
    main()
