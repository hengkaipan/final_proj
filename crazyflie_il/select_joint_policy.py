"""Select a deployable camera classifier using only joint validation flights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from crazyflie_il.evaluate_policies import summarize
from crazyflie_il.policy import AveragedPolicy, load_policy


def group_metrics(rows, actions, ids):
    """Pool complete-flight counts, then score left/straight/right with equal class weight."""
    confusion = sum(np.asarray(rows[str(i)]['confusion']) for i in ids)
    table = np.asarray(actions)
    metrics = summarize(confusion, table)
    direction = np.sign(table[:, 1]).astype(int) + 1
    signs = np.zeros((3, 3), dtype=np.int64)
    np.add.at(signs, (direction[:, None], direction[None, :]), confusion)
    support = signs.sum(1)
    present = support > 0
    correct = np.divide(signs.diagonal(), support, out=np.zeros(3, dtype=float), where=present)
    metrics.update(balanced_direction=float(correct[present].mean()),
                   false_turn_on_straight=float(1-correct[1]) if present[1] else None,
                   opposite_on_turn=float((signs[0,2]+signs[2,0])/(support[0]+support[2]))
                   if support[0]+support[2] else None, direction_confusion=signs.tolist())
    return metrics


def grouped_results(report, split, partition):
    ids = split[partition]
    sources = split['sources']
    groups = {source: [i for i in ids if sources[str(i)]['source'] == source]
              for source in ('personal', 'staff')}
    if partition == 'test':
        groups.update(staff_mixed=[21, 22, 23], staff_new_pilot=[34, 35, 36, 37, 38])
    result = {}
    for condition, candidates in report['conditions'].items():
        result[condition] = {}
        for name, row in candidates.items():
            if set(map(int, row['by_trial'])) != set(ids):
                raise ValueError(f'{name} did not evaluate exactly the {partition} flights')
            result[condition][name] = {label: group_metrics(row['by_trial'], report['actions'], group)
                                       for label, group in groups.items()}
            if 'turn_onsets_by_trial' in row:
                for label, group in groups.items():
                    onsets = row['turn_onsets_by_trial']
                    result[condition][name][label]['turn_onsets'] = {
                        k: sum(onsets.get(str(i), {}).get(k, 0) for i in group)
                        for k in ('events', 'correct_at_start', 'correct_within_250ms')}
    return result


def choose(results, members):
    conditions = ('clean', 'red', 'green', 'dim', 'blur', 'red_dim')
    if set(conditions) != set(results):
        raise ValueError('Selection needs the full six-condition validation suite')
    ranking = {}
    for name in results['clean']:
        if name == 'always_forward':
            continue
        groups = ('personal', 'staff')
        clean = results['clean'][name]
        eligible = all(clean[g]['accuracy'] >= results['clean']['joint'][g]['accuracy'] - .04 for g in groups)
        worst = min(float(np.mean([results[c][name][g]['balanced_direction'] for g in groups])) for c in conditions)
        count = len(members) if name.removesuffix('_mirror') == 'ensemble' else 1
        ranking[name] = {'eligible': eligible, 'worst_balanced_direction': worst,
                         'model_views_per_frame': count * (2 if name.endswith('_mirror') else 1)}
    best = max(v['worst_balanced_direction'] for v in ranking.values() if v['eligible'])
    close = [k for k,v in ranking.items() if v['eligible'] and v['worst_balanced_direction'] >= best - .01]
    winner = min(close, key=lambda k: (ranking[k]['model_views_per_frame'], -ranking[k]['worst_balanced_direction'], k))
    return winner, ranking


def export(checkpoints, winner, reference, out):
    paths = {p.parent.name: p for p in checkpoints}
    name = winner.removesuffix('_mirror')
    selected = list(paths) if name == 'ensemble' else [name]
    mirror = winner.endswith('_mirror')
    loaded = [load_policy(paths[key]) for key in selected]
    first = loaded[0][1]
    for _, saved in loaded:
        for key in ('train_trials','val_trials','quality_manifest_sha256'):
            if saved[key] != first[key]:
                raise ValueError('Averaged members must match the joint split and audit')
        for key in ('crop_top','image_size','action_set'):
            if saved['stats'][key] != first['stats'][key]:
                raise ValueError(f'Incompatible member {key}')
    _, old = load_policy(reference)
    result = {k: first[k] for k in ('stats','train_trials','val_trials','quality_manifest_sha256')}
    result.update(goal_distance_m=old['goal_distance_m'], training_mean_forward_m=first['goal_distance_m'],
                  goal_reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(), selected_variant=winner,
                  member_epochs={n: s['epoch'] for n,(_,s) in zip(selected,loaded)},
                  member_sha256={n: hashlib.sha256(paths[n].read_bytes()).hexdigest() for n in selected})
    if len(loaded) == 1 and not mirror:
        result.update(policy_type=first['policy_type'], model=first['model'], epoch=first['epoch'])
    else:
        model = AveragedPolicy([m for m,_ in loaded], first['stats']['action_set'], mirror)
        result.update(policy_type='average', member_types=[s['policy_type'] for _,s in loaded],
                      model=model.state_dict(), mirror=mirror, epoch=result['member_epochs'])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as f:
        torch.save(result, f)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--checkpoints', nargs='+', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    report = json.loads(args.validation.read_bytes())
    split = json.loads(args.split.read_bytes())
    if report.get('split') != 'validation':
        p.error('Only a validation report may select the model')
    for path in args.checkpoints:
        _, saved = load_policy(path)
        if (saved['train_trials'] != split['train'] or saved['val_trials'] != split['val']
                or saved['quality_manifest_sha256'] != report['quality_manifest_sha256']
                or saved['epoch'] != report['epochs'][path.parent.name]):
            raise ValueError(f'{path} does not match the validation report')
    results = grouped_results(report, split, 'val')
    winner, ranking = choose(results, args.checkpoints)
    export(args.checkpoints, winner, args.reference, args.out / 'best.pt')
    (args.out/'selection.json').write_text(json.dumps({'selected':winner, 'candidates':ranking,
                                                       'validation':results}, indent=2)+'\n')
    print(f'Selected {winner} from {len(ranking)} validation candidates')
