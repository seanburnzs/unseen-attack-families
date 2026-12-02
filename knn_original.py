#!/usr/bin/env python3
"""Paired UNSW-NB15 experiment using k-nearest neighbors. Python 3.12; pandas 2.2.3, numpy 2.3.5,
scikit-learn 1.7.2. Install: python -m pip install pandas==2.2.3 numpy==2.3.5 scikit-learn==1.7.2

Development: python knn.py --family DoS
Final test:  python knn.py --family all --evaluate
Default seeds: 42,43,44. Outputs go to a new results directory; no overwriting.
Q1 uses all 42 predictors; Q2 removes sttl and ct_state_ttl. Metadata never
enters predictors. No tuning or fitting uses test labels or the excluded family.
Timing outputs: timings.csv (each fit), timing_summary.csv, and family_timings.csv.
Fit includes encoding; prediction includes encoding and batch inference.
This is a k-nearest neighbors baseline, not the project's required modern baseline.
"""
import argparse
import hashlib
import json
import platform
import os
from datetime import datetime, timezone
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ['proto', 'service', 'state']
ABLATE = ['sttl', 'ct_state_ttl']


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, info in manifest['files'].items():
        path = root / name
        if not path.exists() or sha256(path) != info['sha256']:
            raise ValueError(f'Missing or changed dataset: {path}')
    data, meta = {}, {}
    for split in ('train', 'validation', 'test'):
        data[split] = pd.read_csv(root / f'{split}.csv', keep_default_na=False)
        meta[split] = pd.read_csv(root / f'{split}_metadata.csv', keep_default_na=False)
        d, m = data[split], meta[split]
        assert list(d.columns) == manifest['features'] + ['label']
        assert len(d) == len(m) and m.source_id.is_unique
        assert np.array_equal(d.label.to_numpy(), m.attack_cat.ne('Normal').astype(int))
        assert set(d.label) == {0, 1}
        numeric = d.drop(columns=CATEGORICAL + ['label'])
        assert np.isfinite(numeric.to_numpy(dtype=float)).all()
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        assert not set(meta[a].feature_group) & set(meta[b].feature_group)
    assert not {'id', 'source_id', 'attack_cat', 'label', 'feature_group'} & set(manifest['features'])
    return manifest, data, meta


def pipeline(features, neighbors, jobs, weights):
    encode = ColumnTransformer([
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), CATEGORICAL),
        ('numeric', StandardScaler(), [c for c in features if c not in CATEGORICAL]),
    ])

    return Pipeline([
        ('encode', encode),
           ('model', KNeighborsClassifier(n_neighbors=neighbors, weights=weights,
               n_jobs=jobs)),
    ])


def threshold_for_fpr(probability, normal, target):
    # KNN probabilities are discrete (multiples of 1 / n_neighbors).  With
    # strict '>', a quantile that is tied at the maximum can legitimately
    # produce zero predicted positives.  This is conservative, but must be
    # reported rather than mistaken for a missing-label or prediction bug.
    values = probability[np.asarray(normal)]
    if not len(values):
        raise ValueError('No benign validation records for threshold calibration')
    return float(np.quantile(values, 1 - target, method='higher'))


def metrics(labels, probability, categories, threshold, family):
    y = np.asarray(labels, dtype=int)
    prediction = probability > threshold
    normal = np.asarray(categories) == 'Normal'
    unseen = np.asarray(categories) == family
    seen = ~normal & ~unseen
    def recall(mask):
        return float(prediction[mask].mean()) if mask.any() else None
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return dict(threshold=threshold, rows=len(y), normal_rows=int(normal.sum()),
        unseen_rows=int(unseen.sum()), seen_attack_rows=int(seen.sum()),
        predicted_positive=int(prediction.sum()),
        normal_probability_max=float(probability[normal].max()) if normal.any() else None,
        attack_probability_max=float(probability[~normal].max()) if (~normal).any() else None,
        unseen_recall=recall(unseen), seen_recall=recall(seen), fpr=recall(normal),
        accuracy=float(accuracy_score(y, prediction)),
        binary_f1=float(f1_score(y, prediction, zero_division=0)),
        average_precision=float(average_precision_score(y, probability)),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def paired_interval(meta, first, second, family, seed=2026, repeats=1000):
    # Paired bootstrap of exact-vector groups on held-out malicious traffic.
    # Predictions are averaged across model seeds before resampling groups.
    mask = meta.attack_cat.eq(family).to_numpy()
    groups, _ = pd.factorize(meta.loc[mask, 'feature_group'])
    difference = np.mean(second, axis=0)[mask] - np.mean(first, axis=0)[mask]
    sums = np.bincount(groups, weights=difference)
    counts = np.bincount(groups)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repeats):
        chosen = rng.integers(0, len(counts), len(counts))
        samples.append(float(sums[chosen].sum() / counts[chosen].sum()))
    return {'family': family, 'metric': 'unseen_recall_Q2_minus_Q1',
        'difference': float(difference.mean()),
        'ci95_low': float(np.quantile(samples, .025)),
        'ci95_high': float(np.quantile(samples, .975)),
        'groups': len(counts), 'bootstrap_repeats': repeats,
        'limitation': 'Exact-vector groups only; related sessions may remain dependent.'}


def main():
    execution_start = perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'data')
    parser.add_argument('--family', default='DoS', help='Attack category or all')
    parser.add_argument('--seeds', default='42,43,44')
    # parser.add_argument('--seeds', default='42')
    parser.add_argument('--neighbors', type=int, default=11)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--target-fpr', type=float, default=.01)
    parser.add_argument('--evaluate', action='store_true', help='Run final test after validation selection')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results')
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    if len(set(seeds)) != len(seeds) or args.neighbors < 1 or not 0 < args.target_fpr < 1:
        parser.error('Use distinct seeds, positive neighbors, and 0 < target-fpr < 1')
    manifest, data, meta = load_data(args.data)
    
    # families = manifest['families'] if args.family == 'all' else [args.family]
    # if not set(families) <= set(manifest['families']):
    #     parser.error(f'Choose all or one of {manifest["families"]}')

    if args.family == 'all':
        families = manifest['families']
    else:
        families = [f.strip() for f in args.family.split(',')]
    if not set(families) <= set(manifest['families']):
        parser.error(f'Choose all or one/more of {manifest["families"]}')


    # The default output directory is commonly left behind by an earlier run.
    # Keep the no-overwrite behavior while making subsequent runs possible.
    output = args.output
    if output.exists():
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output = output.with_name(f'{output.name}_{stamp}')
        suffix = 1
        while output.exists():
            output = args.output.with_name(f'{args.output.name}_{stamp}_{suffix}')
            suffix += 1
    output.mkdir(parents=True, exist_ok=False)
    args.output = output
    rows, selections, intervals = [], [], []
    timings, family_timings = [], []
    def save_timing(record):
        timings.append(record)
        pd.DataFrame(timings).to_csv(args.output / 'timings.csv', index=False)
    for family in families:
        family_start = perf_counter()
        train_mask = meta['train'].attack_cat.ne(family)
        val_mask = meta['validation'].attack_cat.ne(family)
        tr = data['train'].loc[train_mask]
        va = data['validation'].loc[val_mask]
        vm = meta['validation'].loc[val_mask]
        
        # Small fixed validation search on Q1, first seed. Share its chosen
        # hyperparameters with Q2 to isolate the feature ablation.
        candidates = []
        for candidate, (neighbors, weights) in enumerate(
                [(args.neighbors, 'uniform'), (args.neighbors, 'distance')], start=1):
            run_start = perf_counter()
            model = pipeline(manifest['features'], neighbors, args.jobs, weights)
            stage_start = perf_counter()
            model.fit(tr[manifest['features']], tr.label)
            fit_seconds = perf_counter() - stage_start
            stage_start = perf_counter()
            p = model.predict_proba(va[manifest['features']])[:, 1]
            print(np.unique(p[vm.attack_cat.eq('Normal')], return_counts=True))
            print(p[vm.attack_cat.eq('Normal')].max())
            validation_predict_seconds = perf_counter() - stage_start
            threshold = threshold_for_fpr(p, vm.attack_cat.eq('Normal'), args.target_fpr)
            score = metrics(va.label, p, vm.attack_cat, threshold, family)['seen_recall']
            candidates.append((score, neighbors, weights))
            print(f'  selection candidate {candidate}: weights={weights}, '
                f'threshold={threshold:.6g}, predicted positives={int((p > threshold).sum()):,}, '
                f'normal max={p[vm.attack_cat.eq("Normal")].max():.6g}, '
                f'attack max={p[~vm.attack_cat.eq("Normal")].max():.6g}, '
                f'seen recall={score}', flush=True)
            save_timing(dict(phase='selection', family=family, question='Q1', seed=seeds[0],
                candidate=candidate, train_rows=len(tr), validation_rows=len(va), test_rows=0,
                n_neighbors=neighbors, weights=weights, fit_seconds=fit_seconds,
                validation_predict_seconds=validation_predict_seconds, test_predict_seconds=None,
                run_seconds=perf_counter() - run_start))
        chosen = max(candidates, key=lambda c: c[0])  # fixed order resolves ties
        _, neighbors, weights = chosen
        selections.append({'family': family, 'n_neighbors': neighbors, 'weights': weights,
                           'validation_candidates': candidates})
        paired = {'Q1': [], 'Q2': []}
        for question in ('Q1', 'Q2'):
            features = [c for c in manifest['features'] if question == 'Q1' or c not in ABLATE]
            for seed in seeds:
                run_start = perf_counter()
                model = pipeline(features, neighbors, args.jobs, weights)
                stage_start = perf_counter()
                model.fit(tr[features], tr.label)
                fit_seconds = perf_counter() - stage_start
                stage_start = perf_counter()
                pv = model.predict_proba(va[features])[:, 1]
                validation_predict_seconds = perf_counter() - stage_start
                test_predict_seconds = None
                threshold = threshold_for_fpr(pv, vm.attack_cat.eq('Normal'), args.target_fpr)
                row = metrics(va.label, pv, vm.attack_cat, threshold, family)
                rows.append(dict(family=family, question=question, seed=seed, split='validation', **row))
                if args.evaluate:
                    stage_start = perf_counter()
                    pt = model.predict_proba(data['test'][features])[:, 1]
                    test_predict_seconds = perf_counter() - stage_start
                    row = metrics(data['test'].label, pt, meta['test'].attack_cat, threshold, family)
                    rows.append(dict(family=family, question=question, seed=seed, split='test', **row))
                    paired[question].append((pt > threshold).astype(float))
                run_seconds = perf_counter() - run_start
                save_timing(dict(phase='evaluation', family=family, question=question, seed=seed,
                    candidate=None, train_rows=len(tr), validation_rows=len(va),
                    test_rows=len(data['test']) if args.evaluate else 0,
                    n_neighbors=neighbors, weights=weights, fit_seconds=fit_seconds,
                    validation_predict_seconds=validation_predict_seconds, test_predict_seconds=test_predict_seconds,
                    run_seconds=run_seconds))
                print(f'  {question} seed {seed}: {"test" if args.evaluate else "validation"} '
                      f'FPR={row["fpr"]:.4f}, seen recall={row["seen_recall"]:.4f}, '
                        f'unseen recall={row["unseen_recall"]}; threshold={row["threshold"]:.6g}, '
                        f'predicted positives={row["predicted_positive"]:,}; elapsed={run_seconds:.2f}s', flush=True)
        if args.evaluate:
            intervals.append(paired_interval(meta['test'], paired['Q1'], paired['Q2'], family))
        family_timings.append(dict(family=family, elapsed_seconds=perf_counter() - family_start))
        pd.DataFrame(family_timings).to_csv(args.output / 'family_timings.csv', index=False)
    timing_columns = ['fit_seconds', 'validation_predict_seconds', 'test_predict_seconds', 'run_seconds']
    pd.DataFrame(timings).groupby(['phase', 'family', 'question'])[timing_columns].agg(
        ['mean', 'std', 'min', 'max', 'sum']).to_csv(args.output / 'timing_summary.csv')
    result = pd.DataFrame(rows)
    result.to_csv(args.output / 'metrics.csv', index=False)
    report_metrics = ['unseen_recall', 'seen_recall', 'fpr', 'accuracy', 'binary_f1', 'average_precision']
    result.groupby(['family', 'question', 'split'])[report_metrics].agg(['mean', 'std']).to_csv(args.output / 'summary.csv')
    config = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'timing': {'started_utc': started_utc,
                  'finished_utc': datetime.now(timezone.utc).isoformat(),
                  'total_wall_seconds': perf_counter() - execution_start,
                  'platform': platform.platform(), 'machine': platform.machine(),
                  'logical_cpus': os.cpu_count(),
                  'definitions': 'perf_counter wall seconds. Fit includes training-fitted encoding and KNN fitting; prediction includes input column selection, encoding and batch predict_proba. Run includes model construction, fit, calibration and metrics, excluding shared loading, bootstrap and output writes. Family includes selection, six evaluations, bootstrap and incremental timing writes. Total includes loading and result preparation, excludes final run.json write. Times depend on concurrent system load.'},
              'seeds': seeds, 'selections': selections, 'paired_intervals': intervals,
              'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
              'scikit_learn': sklearn.__version__, 'data_manifest_sha256': sha256(args.data / 'manifest.json'),
              'script_sha256': sha256(Path(__file__)),
                  'note': '1% is a planning target on validation normals, not a guaranteed test FPR. '
                      'Validation deliberately excludes the requested family, so unseen_recall=None is expected there. '
                      'KNN probabilities are discrete and strict thresholding can yield zero positives when the calibrated threshold ties the maximum normal probability. '
                      'KNeighborsClassifier is deterministic; the seed values do not create different KNN fits. '
                      'Inspect test FPR differences before attributing recall differences to better detection.'}
    (args.output / 'run.json').write_text(json.dumps(config, indent=2) + '\n')
    print(f'Results saved to {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
