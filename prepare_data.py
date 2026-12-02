#!/usr/bin/env python3
"""Build the prepared partitions in data/ from the two official UNSW-NB15 CSVs.

Usage:
    python prepare_data.py --source <folder with the UNSW-NB15 CSVs> --output data

The source folder must contain UNSW_NB15_training-set.csv and
UNSW_NB15_testing-set.csv from https://research.unsw.edu.au/projects/unsw-nb15-dataset.
Their SHA-256 hashes are checked against data/manifest.json before anything is
written, and every output file is checked against the hashes in the manifest
afterwards, so a successful run reproduces the files the experiments used
byte for byte (pandas 2.2.3, NumPy 2.3.5).

Steps (see also README.md and the paper, Section III-B):
1. Read both source files; keep the 42 predictors, the attack category and the row id.
2. Group rows by exact equality of the 40 predictors shared by Q1 and Q2
   (all predictors except sttl and ct_state_ttl). Group ids follow first
   appearance across the training file and then the test file.
3. Remove training rows whose group also occurs in the test file (10,282 rows).
   Test rows are never removed.
4. Assign each remaining training group to validation with probability 0.2
   (numpy.random.default_rng(42), one draw per group in sorted group-id order).
5. Write train/validation/test predictors with a binary label, matching
   metadata files (source id, attack category, group id) and split counts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {'train': 'UNSW_NB15_training-set.csv', 'test': 'UNSW_NB15_testing-set.csv'}
ABLATE = ['sttl', 'ct_state_ttl']
SEED, VALIDATION_PROBABILITY = 42, 0.2


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, required=True, help='Folder containing the official UNSW-NB15 CSVs')
    parser.add_argument('--output', type=Path, default=here / 'data')
    parser.add_argument('--manifest', type=Path, default=here / 'data' / 'manifest.json')
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    features = manifest['features']
    shared = [c for c in features if c not in ABLATE]

    frames = {}
    for split, name in SOURCES.items():
        path = args.source / name
        expected = manifest['sources'][split]['sha256']
        if sha256(path) != expected:
            raise SystemExit(f'{path} does not match the manifest hash; download the official file again.')
        # Typed values define the groups; the original text of each value is
        # written out unchanged, so no number is reformatted.
        frame = pd.read_csv(path, encoding='utf-8-sig', keep_default_na=False)
        text = pd.read_csv(path, encoding='utf-8-sig', keep_default_na=False, dtype=str)
        frame[[f'text_{c}' for c in features]] = text[features].to_numpy()
        frames[split] = frame.rename(columns={'id': 'source_id'})

    combined = pd.concat([frames['train'][shared], frames['test'][shared]], ignore_index=True)
    groups = combined.groupby(shared, sort=False, dropna=False).ngroup().to_numpy()
    frames['train']['feature_group'] = groups[:len(frames['train'])]
    frames['test']['feature_group'] = groups[len(frames['train']):]

    overlap = frames['train'].feature_group.isin(set(frames['test'].feature_group))
    retained = frames['train'][~overlap]
    retained_groups = np.sort(retained.feature_group.unique())
    draws = np.random.default_rng(SEED).random(len(retained_groups))
    validation_groups = set(retained_groups[draws < VALIDATION_PROBABILITY])
    is_validation = retained.feature_group.isin(validation_groups)
    parts = {'train': retained[~is_validation], 'validation': retained[is_validation], 'test': frames['test']}

    args.output.mkdir(parents=True, exist_ok=True)
    counts = []
    for split, frame in parts.items():
        labels = frame.attack_cat.ne('Normal').astype(int)
        out = frame[[f'text_{c}' for c in features]].set_axis(features, axis=1)
        out.assign(label=labels).to_csv(args.output / f'{split}.csv', index=False)
        frame[['source_id', 'attack_cat', 'feature_group']].to_csv(args.output / f'{split}_metadata.csv', index=False)
        for category, rows in frame.attack_cat.value_counts().items():
            counts.append({'split': split, 'attack_category': category, 'rows': rows})
    pd.DataFrame(counts).to_csv(args.output / 'split_counts.csv', index=False)

    print(f'Removed {int(overlap.sum()):,} training rows that share a feature group with the test file.')
    print(', '.join(f'{split}: {len(frame):,} rows' for split, frame in parts.items()))
    mismatched = [name for name, info in manifest['files'].items() if sha256(args.output / name) != info['sha256']]
    if mismatched:
        raise SystemExit('Output differs from the manifest: ' + ', '.join(mismatched))
    print('All prepared files match the SHA-256 hashes in the manifest.')


if __name__ == '__main__':
    main()
