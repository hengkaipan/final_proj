"""Build a non-destructive frame exclusion manifest for recorded Crazyflie demos."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import groupby
import json
from pathlib import Path

import cv2
import numpy as np


def runs(indices):
    """Inclusive intervals of consecutive row numbers."""
    return [[chunk[0], chunk[-1]] for _, group in groupby(enumerate(indices), lambda r: r[1] - r[0])
            if (chunk := [i for _, i in group])]


def camera_loss(image):
    # A receiver can deliver valid JPEGs of monochrome snow or a flat screen.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(gray, (32, 20), interpolation=cv2.INTER_AREA).astype(np.float32)
    colors = cv2.resize(image, (32, 20), interpolation=cv2.INTER_AREA).astype(np.float32)
    chroma = np.ptp(colors, axis=2).mean()
    lateral_contrast = np.sqrt(np.mean((thumb - thumb.mean(axis=1, keepdims=True)) ** 2))
    flat = thumb.std() < 4 and lateral_contrast < 3
    dark_loss = thumb.mean() < 65 and (chroma < 5 or lateral_contrast < 18)
    return bool(flat or dark_loss), thumb


def review_candidates(trial):
    """Rank camera misalignment using the fixed edges of both prop guards within a flight."""
    rows = json.loads((trial / 'data_log.json').read_text())
    paths, thumbnails = [], []
    for row in rows:
        path = trial / row['image_path']
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            thumbnails.append(cv2.resize(image, (160, 92), interpolation=cv2.INTER_AREA)[12:56])
            paths.append(path)
    if not paths:
        return []
    gradient = np.diff(np.array(thumbnails, dtype=np.float32), axis=1)
    scores = []
    for side in (gradient[:, :, :37], gradient[:, :, -37:]):
        template = np.median(side[::6], axis=0)
        edges = np.abs(template) >= np.percentile(np.abs(template), 94)
        ref = template[edges]
        values = side[:, edges]
        norm = np.linalg.norm(values, axis=1) * np.linalg.norm(ref)
        scores.append((values * ref).sum(axis=1) / (norm + 1e-4))
    return list(zip(np.maximum(*scores), paths))


def write_review_sheet(trials, output):
    # Some readable pictures move both guards a few rows. Rank for inspection only.
    candidates = sorted(pair for trial in trials for pair in review_candidates(trial))[:56]
    if not candidates:
        raise ValueError('No images available for the review sheet')
    sheet = np.full((((len(candidates) + 6) // 7) * 120, 7 * 174, 3), 255, dtype=np.uint8)
    for i, (score, path) in enumerate(candidates):
        y, x = (i // 7) * 120, (i % 7) * 174
        sheet[y:y+96, x:x+174] = cv2.resize(cv2.imread(str(path)), (174, 96))
        label = f"{path.parents[1].name}/{path.stem.rsplit('_', 1)[-1]} {score:.2f}"
        cv2.putText(sheet, label, (x+2, y+112), cv2.FONT_HERSHEY_SIMPLEX, .36, (0,0,0), 1, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet):
        raise OSError(f'Could not write {output}')


def audit_trial(d, reviewed=None):
    log_bytes = (d / 'data_log.json').read_bytes()
    meta_bytes = (d / 'metadata.json').read_bytes()
    rows, meta = json.loads(log_bytes), json.loads(meta_bytes)
    n = len(rows)
    if not n or n != meta['total_timesteps']:
        raise ValueError(f'{d}: inconsistent frame count')
    times = np.array([r['timestamp'] for r in rows])
    actions = np.array([r['action'] for r in rows], dtype=float)
    states = np.array([[r['state'][k] for k in ('x','y','z','vx','vy','vz','roll','pitch','yaw')]
                       for r in rows])
    if (not np.isfinite(times).all() or not (np.diff(times) > 0).all() or
            actions.shape != (n, 4) or not np.isfinite(actions).all() or not np.isfinite(states).all()):
        raise ValueError(f'{d}: invalid timestamps, telemetry, or commands')
    paths = [Path(r['image_path']) for r in rows]
    reviewed = reviewed or {}
    if reviewed.keys() - {str(p) for p in paths}:
        raise ValueError(f'{d}: reviewed images missing from log')
    timesteps = [r['timestep'] for r in rows]
    # Edited staff flights preserve original frame numbers; masks always index log rows.
    if (len(set(paths)) != n or any(p.is_absolute() or '..' in p.parts for p in paths)
            or not all(isinstance(k, int) and k >= 0 for k in timesteps)
            or any(b <= a for a,b in zip(timesteps, timesteps[1:]))):
        raise ValueError(f'{d}: inconsistent image paths or frame indices')

    moving = actions.any(axis=1)
    active = np.flatnonzero(moving)
    endpoint = np.ones(n, dtype=bool)
    if len(active):
        endpoint[active[0]:active[-1]+1] = False
    speed = np.linalg.norm(states[:,3:6], axis=1)
    paused = np.zeros(n, dtype=bool)
    for lo, hi in runs(np.flatnonzero(~moving & ~endpoint).tolist()):
        if times[hi] - times[lo] >= 0.50:
            paused[lo:hi+1] = (speed[lo:hi+1] < .05) & (times[lo:hi+1] - times[lo] >= .25)

    prior = prior_thumb = None
    reasons, near_frozen = [], []
    image_issues = Counter()
    for i, path in enumerate(paths):
        filename = d / path
        image = cv2.imread(str(filename)) if filename.is_file() else None
        reason = None
        thumb = None
        if image is None or list(image.shape) != meta['image_shape']:
            reason = 'unreadable_or_wrong_shape'
        else:
            lost, thumb = camera_loss(image)
            if lost:
                reason = 'lost_picture'
            elif prior is not None and np.array_equal(image, prior):
                reason = 'repeated_image'
            if prior_thumb is not None and np.abs(thumb-prior_thumb).mean() <= .5:
                near_frozen.append(i)
        prior, prior_thumb = image, thumb
        if reason:
            image_issues[reason] += 1
        if str(path) in reviewed:
            if hashlib.sha256(filename.read_bytes()).hexdigest() != reviewed[str(path)]:
                raise ValueError(f'{filename}: reviewed image has changed')
            if not reason:
                reason = 'reviewed_severe_tearing'
                image_issues[reason] += 1
        reasons.append(reason or ('endpoint_idle' if endpoint[i] else 'stationary_pause' if paused[i] else 'keep'))
    exclusion = {r: runs([i for i, value in enumerate(reasons) if value == r])
                 for r in sorted(set(reasons) - {'keep'})}
    kept = [i for i, r in enumerate(reasons) if r == 'keep']
    if not kept:
        raise ValueError(f'{d}: no usable observations')
    return {
        'log_sha256': hashlib.sha256(log_bytes).hexdigest(),
        'metadata_sha256': hashlib.sha256(meta_bytes).hexdigest(),
        'raw': n, 'kept': len(kept), 'excluded_ranges_inclusive': exclusion,
        'image_issues': dict(image_issues), 'internal_idle_before': int((~moving & ~endpoint).sum()),
        'internal_idle_kept': int((~moving[kept]).sum()),
        'slow_while_commanded': int((moving & (speed < .05)).sum()),
        'slow_commanded_intervals_over_half_second': [
            [a,b] for a,b in runs(np.flatnonzero(moving & (speed < .05)).tolist()) if times[b]-times[a]>=.5],
        'near_frozen_intervals_over_quarter_second': [
            [a-1,b] for a,b in runs(near_frozen) if times[b]-times[a-1]>=.25],
        'timestamp_gaps_over_0.1s': np.flatnonzero(np.diff(times) > .1).tolist(),
        'max_interval_s': float(np.diff(times).max()) if n > 1 else None,
        'observed_hz': float((n-1)/(times[-1]-times[0])) if n > 1 else None,
        'forward_distance_m': float(states[-1,0]-states[0,0]),
        'actions_kept': dict(Counter(','.join(f'{v:g}' for v in actions[i]) for i in kept)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reviewed', type=Path, help='Optional reviewed exclusions keyed by trial and image path, with SHA-256 fingerprints')
    parser.add_argument('--review-sheet', type=Path, help='Write a contact sheet of up to 56 frames with unusual guard geometry')
    args = parser.parse_args()
    trials = sorted(d for d in args.data.glob('trial_*') if d.is_dir())
    if not trials:
        parser.error('No trials found')
    reviewed = json.loads(args.reviewed.read_text()) if args.reviewed else {}
    if reviewed.keys() - {d.name for d in trials}:
        parser.error('Reviewed exclusions refer to trials outside this dataset')
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(zip([d.name for d in trials], pool.map(audit_trial, trials, [reviewed.get(d.name) for d in trials])))
    counts = Counter()
    for trial in results.values():
        for reason, ranges in trial['excluded_ranges_inclusive'].items():
            counts[reason] += sum(b-a+1 for a,b in ranges)
    manifest = {'version': 1, 'trials': results, 'excluded_counts': dict(counts),
                'raw': sum(v['raw'] for v in results.values()), 'kept': sum(v['kept'] for v in results.values())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write('\n')
    print(f"{len(results)} trials, {manifest['raw']} frames, {manifest['kept']} kept, exclusions {dict(counts)}")
    if args.review_sheet:
        write_review_sheet(trials, args.review_sheet)


if __name__ == '__main__':
    main()
