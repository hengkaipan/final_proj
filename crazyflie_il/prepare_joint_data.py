"""Prepare the 38-staff/21-personal comparison by reference, using the course's trial numbering."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare(staff, personal, staff_audit, personal_audit, out):
    if out.exists():
        raise FileExistsError(f"Choose a new directory: {out}")
    # Separate the mixed-color staff session and all flights from the third staff pilot.
    # Personal IDs move up by 38 so the staff and personal log paths remain unambiguous.
    val = {3, 8, 12, 17, 26, 31, 38+4, 38+16}
    test = {21, 22, 23, 34, 35, 36, 37, 38, 38+11, 38+15, 38+18, 38+20}
    manifest = {"version": 1, "trials": {}, "raw": 0, "kept": 0, "excluded_counts": Counter()}
    sources = {}
    fingerprints = {}
    shared = set()
    corpus_hash = hashlib.sha256()
    frame_counts = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staging = Path(temporary) / 'joint'
        (staging / 'data').mkdir(parents=True)
        for source, root, audit_path, offset, count in [
            ('staff', staff, staff_audit, 0, 38), ('personal', personal, personal_audit, 38, 21)
        ]:
            audit = json.loads(audit_path.read_bytes())
            expected = {f'trial_{i:02d}' for i in range(1, count+1)}
            if audit['version'] != 1 or set(audit['trials']) != expected:
                raise ValueError(f'Expected the reviewed {count}-flight {source} dataset')
            for original_name, record in sorted(audit['trials'].items()):
                original = root / original_name
                for fname, key in [('data_log.json', 'log_sha256'), ('metadata.json', 'metadata_sha256')]:
                    if hashlib.sha256((original / fname).read_bytes()).hexdigest() != record[key]:
                        raise ValueError(f'{original / fname} differs from its audit')
                trial_id = int(original_name.split('_')[-1]) + offset
                name = f'trial_{trial_id:02d}'
                partition = 'val' if trial_id in val else 'test' if trial_id in test else 'train'
                excluded = {i for ranges in record['excluded_ranges_inclusive'].values()
                            for lo, hi in ranges for i in range(lo, hi+1)}
                for i, entry in enumerate(json.loads((original/'data_log.json').read_bytes())):
                    if i in excluded:
                        continue
                    digest = hashlib.sha256((original/entry['image_path']).read_bytes()).digest()
                    corpus_hash.update(f'{name}/{i}:'.encode() + digest)
                    if fingerprints.setdefault(digest, partition) != partition:
                        shared.add(digest)
                    frame_counts[f'{partition}_{source}'] += 1
                # Calculate the path from the final location, not the transient staging directory.
                (staging / 'data' / name).symlink_to(os.path.relpath(original.resolve(), (out / 'data').resolve()))
                manifest['trials'][name] = record
                sources[trial_id] = {'source': source, 'original': original_name,
                                     'collector': json.loads((original/'metadata.json').read_bytes()).get('collector', 'personal')}
            for key in ('raw', 'kept'):
                manifest[key] += audit[key]
            manifest['excluded_counts'].update(audit['excluded_counts'])
        split = {'train': sorted(sources.keys() - val - test), 'val': sorted(val), 'test': sorted(test),
                 'sources': sources}
        integrity = {'frames': frame_counts, 'retained_frame_sha256': corpus_hash.hexdigest(),
                     'cross_partition_duplicate_image_hashes': len(shared)}
        for name, obj in [('quality.json', manifest), ('split.json', split), ('integrity.json', integrity)]:
            (staging / name).write_text(json.dumps(obj, indent=2) + '\n')
        staging.rename(out)
    return split


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('staff', 'personal', 'staff-audit', 'personal-audit', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    s = prepare(args.staff, args.personal, args.staff_audit, args.personal_audit, args.out)
    print({k: len(s[k]) for k in ('train','val','test')})
