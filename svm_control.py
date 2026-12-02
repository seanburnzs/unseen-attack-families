#!/usr/bin/env python3
"""All-family control copy of svm_mac.py: --families NONE excludes nothing.
Only changes: accept NONE, skip held-out checks/intervals for it.

UNSW-NB15 SVM experiment aligned with the supplied Random Forest protocol.

Q1 uses all predictors; Q2 removes sttl and ct_state_ttl only. Each held-out
attack family is excluded from training AND validation. Selection uses Q1,
the first seed, and validation seen recall after normal-only FPR calibration.
The selected parameters are shared by Q1 and Q2; test never selects settings.

Intentional differences: numeric StandardScaler, SVC decision scores,
class_weight='balanced' instead of RF's per-bootstrap 'balanced_subsample',
and one seed by default (probability=False SVC does not use random_state).
Two predeclared candidates match RF's candidate count and selection rule,
not its parameter space or computational budget. gamma='scale' is recomputed
at every fit and can have different effective values between Q1 and Q2.

Run: python svm_mac.py --data data.zip --output results_svm_final
Development: add --families DoS --validation-only
Completed selection fits and evaluations are checkpointed. Interrupted fits
restart. Changed code, data, settings or versions require a new output folder.
"""
import hashlib
import json
import platform
import time
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import argparse
import os
import sys
import tempfile
import fcntl
import scipy

def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value, flush=True)

CATEGORICAL = ['proto', 'service', 'state']
ABLATE = ['sttl', 'ct_state_ttl']
# Predeclared candidate order also resolves validation ties.
CANDIDATES = [{'C': 1.0, 'gamma': 'scale'}, {'C': 10.0, 'gamma': 'scale'}]
print('Python', platform.python_version(), '| pandas', pd.__version__,
      '| numpy', np.__version__, '| sklearn', sklearn.__version__)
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
def threshold_for_fpr(probability, normal, target):
    # Strict '>' handles probability ties conservatively. Only validation normals.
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
def pipeline(features, seed, C=1.0, gamma='scale'):
    encode = ColumnTransformer([
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), CATEGORICAL),
        ('numeric', StandardScaler(), [c for c in features if c not in CATEGORICAL]),
    ])
    return Pipeline([
        ('encode', encode),
        ('model', SVC(kernel='rbf', C=C, gamma=gamma, class_weight='balanced',
                      probability=False, random_state=seed, cache_size=512)),
    ])

def model_score(model, frame):
    # Class order ensures positive scores refer to attack label 1.
    assert np.array_equal(model.named_steps['model'].classes_, [0, 1])
    return model.decision_function(frame)


def atomic_text(path, text):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_job(path, payload, prediction):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, payload=np.asarray(json.dumps(payload)), prediction=prediction)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def extract_data(archive, destination):
    # Extract into a fresh temporary directory; reject paths outside it.
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            target = (destination / entry.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Unsafe ZIP path: ' + entry.filename)
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('ZIP symlinks are not supported')
        z.extractall(destination)
    candidates = [p for p in destination.rglob('manifest.json') if '__MACOSX' not in p.parts]
    if len(candidates) != 1:
        raise ValueError('data.zip must contain exactly one team manifest.json')
    root = candidates[0].parent
    manifest = json.loads(candidates[0].read_text())
    for name in manifest['files']:
        if not (root / name).resolve().is_relative_to(root.resolve()):
            raise ValueError('Unsafe manifest path')
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path('data.zip'))
    parser.add_argument('--output', type=Path, default=Path('results_svm_final'))
    parser.add_argument('--families', nargs='+', help='Default: all manifest families. Example: --families DoS')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--target-fpr', type=float, default=0.01)
    parser.add_argument('--validation-only', action='store_true',
                        help='Run selection and validation without test scoring')
    args = parser.parse_args()
    if not 0 < args.target_fpr < 1:
        parser.error('target-fpr must be between 0 and 1')
    if sys.flags.optimize:
        raise RuntimeError('Do not use python -O: data assertions must remain enabled')
    OUTPUT = args.output.expanduser().resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # flock is released by the OS on normal exit, interruption or process death.
    lock = (OUTPUT / '.run.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another process is using this output folder')
    archive_path = args.data.expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f'Place data.zip here or use --data: {archive_path}')
    QUESTIONS, SEEDS, TARGET_FPR, EVALUATE = ['Q1', 'Q2'], args.seeds, args.target_fpr, not args.validation_only
    FAMILIES_TO_RUN = args.families
    if not SEEDS or len(set(SEEDS)) != len(SEEDS):
        raise ValueError('Provide distinct seeds')
    scratch = tempfile.TemporaryDirectory(prefix='svm_data_')
    root = extract_data(archive_path, Path(scratch.name))
    manifest, data, meta = load_data(root)
    if len(manifest['features']) != 42 or not set(ABLATE).issubset(manifest['features']):
        raise ValueError('Expected the team 42-feature schema including both ablation columns')
    families = list(manifest['families']) if FAMILIES_TO_RUN is None else list(FAMILIES_TO_RUN)
    if not families or len(set(families)) != len(families) or not set(families) <= set(manifest['families']) | {'NONE'}:
        raise ValueError(f'Choose distinct attack families from {manifest["families"]}')
    if 'Normal' in families:
        raise ValueError('Normal cannot be an excluded attack family')
    counts = pd.DataFrame({s: meta[s].attack_cat.value_counts() for s in data}).fillna(0).astype(int)
    display(counts)
    counts.to_csv(OUTPUT / 'input_counts.csv')
    for family in families:
        for split in ('train', 'validation', 'test'):
            if family != 'NONE' and not meta[split].attack_cat.eq(family).any():
                raise ValueError(f'{family} missing in {split}')
    print('Excluded attack families:', families)
    print('Planned fits including selection:', len(families) * (len(CANDIDATES) + len(QUESTIONS) * len(SEEDS)))
    print('Evaluation mode:', 'full test' if EVALUATE else 'validation only')
    print('Shared full test rows:', len(data['test']))

    identity = dict(script_sha256=sha256(Path(__file__)), data_zip_sha256=sha256(archive_path),
        manifest_sha256=sha256(root / 'manifest.json'), families=families, questions=QUESTIONS,
        seeds=SEEDS, target_fpr=TARGET_FPR, evaluate=EVALUATE, candidates=CANDIDATES, python=platform.python_version(),
        numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__)
    identity_path = OUTPUT / 'resume_identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('Data, code, settings or versions differ. Use a NEW --output folder.')
    else:
        if (OUTPUT / 'jobs').exists() or (OUTPUT / 'metrics.csv').exists():
            raise ValueError('Unrecognized existing results. Use a NEW --output folder.')
        atomic_text(identity_path, json.dumps(identity, indent=2))
    job_dir = OUTPUT / 'jobs'
    job_dir.mkdir(exist_ok=True)
    # Needed to reconstruct paired intervals even after Q1 has completed and Q2 was interrupted.
    meta['test'].to_csv(OUTPUT / 'test_metadata.csv', index=False)
    rows, timings, intervals = [], [], []
    score_audits, default_validation_rows, scale_audits = [], [], []
    report_metrics = ['unseen_recall', 'seen_recall', 'fpr', 'accuracy', 'binary_f1', 'average_precision']

    config = {
        'arguments': {'data': str(root), 'family': 'all' if FAMILIES_TO_RUN is None else families, 'families': families, 'target_fpr': TARGET_FPR,
                      'evaluate': EVALUATE, 'run_mode': 'all_families_paired', 'questions': QUESTIONS},
        'seeds': SEEDS, 'selections': [], 'paired_intervals': [],
        'model': {'class': 'SVC', 'kernel': 'rbf', 'candidates': CANDIDATES,
                  'class_weight': 'balanced', 'probability': False,
                  'cache_size': 512, 'score': 'decision_function'},
        'selection_policy': 'Q1 / first seed; maximize validation seen recall at calibrated FPR; first candidate wins ties; reuse for Q2',
        'weighting_difference': 'SVM balanced uses full training class counts; RF balanced_subsample uses each bootstrap sample',
        'preprocessing': 'Team categorical OneHotEncoder + training-fitted numeric StandardScaler',
        'scaling_scope': 'Numeric predictors only; one-hot indicators remain 0/1',
        'revision': 'SVM_Mac_Final_RF_Aligned_v2',
        'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
        'scikit_learn': sklearn.__version__, 'timings': [],
        'data_manifest_sha256': sha256(root / 'manifest.json'),
        'reference_rf_script_sha256': 'a6ca9fd289e95ea91b337a83ae268c7b85f1fd4f3b2e74a1bcf239a1918cbdbd',
        'note': '1% is a planning target on validation normals, not a guaranteed test FPR. '
                'Two predeclared candidates selected using validation only. Decision scores are not probabilities. '
                'Seed changes do not randomize this deterministic SVC. '
                'All requested families use Q1/Q2. One seed by default because SVC is deterministic. '
    }
    config['mac_identity'] = identity
    config['timing_definitions'] = {
        'fit_seconds': 'Training-fitted preprocessing and estimator fit; same scope as RF.',
        'validation_predict_seconds': 'Input column selection, preprocessing and batch decision_function only; same scope as RF prediction.',
        'test_predict_seconds': 'Input column selection, preprocessing and batch decision_function only; same scope as RF prediction.',
        'run_seconds': 'Construction, fit, calibration and metrics; excludes extra diagnostics and checkpoint writes.',
        'resume': 'Stored durations refer to original completed work, not checkpoint loading.'}
    config['status'] = 'running'
    config['completed_models'] = []
    config['completed_families'] = []
    atomic_text(OUTPUT / 'run.json', json.dumps(config, indent=2) + '\n')


    def save_checkpoint():
        result = pd.DataFrame(rows)
        result.to_csv(OUTPUT / 'metrics.csv', index=False)
        if not result.empty:
            result.groupby(['family', 'question', 'split'])[report_metrics].agg(['mean', 'std']).to_csv(OUTPUT / 'summary.csv')
        pd.DataFrame(timings).to_csv(OUTPUT / 'timings.csv', index=False)
        pd.DataFrame(score_audits).to_csv(OUTPUT / 'validation_score_quantiles.csv', index=False)
        pd.DataFrame(default_validation_rows).to_csv(OUTPUT / 'validation_default_threshold_DIAGNOSTIC.csv', index=False)
        pd.DataFrame(scale_audits).to_csv(OUTPUT / 'numeric_scaling_audit.csv', index=False)
        config['timings'] = timings
        config['paired_intervals'] = intervals
        config['completed_models'] = [dict(family=r['family'], question=r['question'], seed=r['seed']) for r in timings if r['phase'] == 'evaluation']
        atomic_text(OUTPUT / 'run.json', json.dumps(config, indent=2) + '\n')

    for family_index, FAMILY in enumerate(families, start=1):
        # Same family holdout as RF; redo from the unchanged base data each time.
        train_mask = meta['train'].attack_cat.ne(FAMILY)
        val_mask = meta['validation'].attack_cat.ne(FAMILY)
        tr = data['train'].loc[train_mask]
        va = data['validation'].loc[val_mask]
        vm = meta['validation'].loc[val_mask]
        assert not meta['train'].loc[train_mask].attack_cat.eq(FAMILY).any()
        assert not vm.attack_cat.eq(FAMILY).any()
        assert set(tr.label) == {0, 1}
        assert vm.attack_cat.eq('Normal').any()
        assert vm.attack_cat.ne('Normal').any()
        print(f'[{family_index}/{len(families)}] Exclude {FAMILY}: train={len(tr):,}, validation={len(va):,}', flush=True)
        # Match RF: selection on Q1 / first seed, shared parameters for Q2.
        candidates = []
        for candidate_index, parameters in enumerate(CANDIDATES, start=1):
            selection_path = job_dir / f'{family_index:02d}_selection_{candidate_index}.json'
            selection_key = [FAMILY, candidate_index, SEEDS[0], parameters]
            if selection_path.exists():
                record = json.loads(selection_path.read_text())
                if record['key'] != selection_key:
                    raise ValueError(f'Invalid selection checkpoint: {selection_path}')
                print(f'  RESUME selection {candidate_index}: {FAMILY}', flush=True)
            else:
                print(f'  Select candidate {candidate_index}: {parameters}', flush=True)
                run_start = time.perf_counter()
                model = pipeline(manifest['features'], SEEDS[0], **parameters)
                start = time.perf_counter()
                model.fit(tr[manifest['features']], tr.label)
                fit_seconds = time.perf_counter() - start
                if model.named_steps['model'].fit_status_ != 0:
                    raise RuntimeError('SVM selection fit did not converge')
                start = time.perf_counter()
                pv = model_score(model, va[manifest['features']])
                validation_predict_seconds = time.perf_counter() - start
                threshold = threshold_for_fpr(pv, vm.attack_cat.eq('Normal'), TARGET_FPR)
                score = metrics(va.label, pv, vm.attack_cat, threshold, FAMILY)['seen_recall']
                record = {'key': selection_key, 'parameters': parameters,
                    'seen_recall': score, 'threshold': threshold,
                    'timing': dict(phase='selection', family=FAMILY, question='Q1',
                        seed=SEEDS[0], candidate=candidate_index, **parameters,
                        train_rows=len(tr), validation_rows=len(va), test_rows=0,
                        fit_seconds=fit_seconds, validation_predict_seconds=validation_predict_seconds,
                        test_predict_seconds=None, run_seconds=time.perf_counter() - run_start)}
                atomic_text(selection_path, json.dumps(record, indent=2))
            candidates.append(record)
            timings.append(record['timing'])
            save_checkpoint()
        chosen = max(candidates, key=lambda record: record['seen_recall'])
        parameters = chosen['parameters']
        config['selections'].append({'family': FAMILY, **parameters,
            'selection_seed': SEEDS[0], 'validation_candidates': [
                {'parameters': r['parameters'], 'seen_recall': r['seen_recall'],
                 'threshold': r['threshold']} for r in candidates]})
        print(f'  Selected: {parameters}', flush=True)
        save_checkpoint()
        paired = {'Q1': [], 'Q2': []}
        for question in QUESTIONS:
            features = [c for c in manifest['features'] if question == 'Q1' or c not in ABLATE]
            assert len(features) == (42 if question == 'Q1' else 40)
            for seed in SEEDS:
                job_path = job_dir / f'{family_index:02d}_{question}_{seed}.npz'
                collections = {'rows': rows, 'timings': timings, 'score_audits': score_audits,
                    'default_validation_rows': default_validation_rows, 'scale_audits': scale_audits}
                if job_path.exists():
                    with np.load(job_path, allow_pickle=False) as saved:
                        payload = json.loads(saved['payload'].item())
                        prediction = saved['prediction'].copy()
                    if payload['key'] != [FAMILY, question, seed] or prediction.shape != ((len(meta['test']),) if EVALUATE else (0,)):
                        raise ValueError(f'Invalid checkpoint: {job_path}')
                    for key, collection in collections.items():
                        collection.extend(payload[key])
                    if EVALUATE:
                        paired[question].append(prediction.astype(float))
                    print(f'  RESUME: {FAMILY}, {question}, seed={seed}: completed; skip fit', flush=True)
                    save_checkpoint()
                    continue
                offsets = {key: len(collection) for key, collection in collections.items()}
                print(f'  Start fit: {FAMILY}, {question}, seed={seed}', flush=True)
                run_start = time.perf_counter()
                model = pipeline(features, seed, **parameters)
                start = time.perf_counter()
                model.fit(tr[features], tr.label)
                fit_seconds = time.perf_counter() - start
                if model.named_steps['model'].fit_status_ != 0:
                    raise RuntimeError('SVM did not converge')
                print(f'  Fit complete: {fit_seconds:.1f}s. Validation scoring...', flush=True)
                start = time.perf_counter()
                pv = model_score(model, va[features])
                validation_predict_seconds = time.perf_counter() - start
                threshold = threshold_for_fpr(pv, vm.attack_cat.eq('Normal'), TARGET_FPR)
                row = metrics(va.label, pv, vm.attack_cat, threshold, FAMILY)
                rows.append(dict(family=FAMILY, question=question, seed=seed, split='validation', **row))
                test_predict_seconds = None
                if EVALUATE:
                    print('  Test scoring...', flush=True)
                    start = time.perf_counter()
                    pt = model_score(model, data['test'][features])
                    test_predict_seconds = time.perf_counter() - start
                    row = metrics(data['test'].label, pt, meta['test'].attack_cat, threshold, FAMILY)
                    rows.append(dict(family=FAMILY, question=question, seed=seed, split='test', **row))
                    paired[question].append((pt > threshold).astype(float))
                timings.append(dict(phase='evaluation', family=FAMILY, question=question,
                    seed=seed, candidate=None, **parameters, train_rows=len(tr),
                    validation_rows=len(va), test_rows=len(data['test']) if EVALUATE else 0,
                    fit_seconds=fit_seconds, validation_predict_seconds=validation_predict_seconds,
                    test_predict_seconds=test_predict_seconds, run_seconds=time.perf_counter() - run_start))
                # Diagnostics do not select settings or change primary predictions.
                scaler = model.named_steps['encode'].named_transformers_['numeric']
                numeric_features = [c for c in features if c not in CATEGORICAL]
                assert np.all(np.asarray(scaler.n_samples_seen_) == len(tr))
                np.testing.assert_allclose(scaler.mean_, tr[numeric_features].mean().to_numpy(), rtol=1e-6, atol=1e-8)
                for name, mean, scale in zip(numeric_features, scaler.mean_, scaler.scale_):
                    scale_audits.append(dict(family=FAMILY, question=question, seed=seed, feature=name,
                        training_mean=float(mean), training_scale=float(scale)))
                effective_gamma = float(model.named_steps['model']._gamma)
                for audit in scale_audits[offsets['scale_audits']:]:
                    audit['effective_gamma'] = effective_gamma
                default_validation_rows.append(dict(family=FAMILY, question=question, seed=seed,
                    split='validation', policy='DIAGNOSTIC_ONLY_default_score_0',
                    **metrics(va.label, pv, vm.attack_cat, 0.0, FAMILY)))
                for group_name, mask in [('normal', vm.attack_cat.eq('Normal').to_numpy()),
                                         ('seen_attack', vm.attack_cat.ne('Normal').to_numpy())]:
                    values = pv[mask]
                    quantiles = np.quantile(values, [0, .5, .9, .99, 1])
                    score_audits.append(dict(family=FAMILY, question=question, seed=seed, split='validation',
                        group=group_name, n=len(values), minimum=float(quantiles[0]), median=float(quantiles[1]),
                        p90=float(quantiles[2]), p99=float(quantiles[3]), maximum=float(quantiles[4]),
                        calibrated_threshold=threshold))

                payload = {key: collection[offsets[key]:] for key, collection in collections.items()}
                payload['key'] = [FAMILY, question, seed]
                write_job(job_path, payload, (pt > threshold).astype(np.uint8) if EVALUATE else np.empty(0, dtype=np.uint8))
                save_checkpoint()
                unseen_text = 'N/A' if row['unseen_recall'] is None else f"{row['unseen_recall']:.2%}"
                print(f"  {FAMILY} {question}: unseen={unseen_text}, seen={row['seen_recall']:.2%}, FPR={row['fpr']:.2%}", flush=True)
        if EVALUATE and FAMILY != 'NONE':
            intervals.append(paired_interval(meta['test'], paired['Q1'], paired['Q2'], FAMILY))
        config['completed_families'].append(FAMILY)
        save_checkpoint()
    timing_columns = ['fit_seconds', 'validation_predict_seconds', 'test_predict_seconds', 'run_seconds']
    pd.DataFrame(timings).groupby(['phase', 'family', 'question'])[timing_columns].agg(
        ['mean', 'std', 'min', 'max', 'sum']).to_csv(OUTPUT / 'timing_summary.csv')
    config['status'] = 'completed'
    save_checkpoint()
    result = pd.DataFrame(rows)
    display(result)
    print('All requested experiments completed')
    if EVALUATE and 'NONE' not in families:
        test_results = result.loc[result['split'].eq('test')]
        comparison_rows = []
        for family in families:
            selected = test_results.loc[test_results.family.eq(family)]
            means = selected.groupby('question')[report_metrics].mean()
            ci = next(x for x in intervals if x['family'] == family)
            comparison_rows.append({
                'excluded_family': family,
                'test_attacks': int(meta['test'].attack_cat.eq(family).sum()),
                'Q1_unseen_recall_pct': 100 * means.loc['Q1', 'unseen_recall'],
                'Q2_unseen_recall_pct': 100 * means.loc['Q2', 'unseen_recall'],
                'change_Q2_minus_Q1_pp': 100 * (means.loc['Q2', 'unseen_recall'] - means.loc['Q1', 'unseen_recall']),
                'Q1_seen_recall_pct': 100 * means.loc['Q1', 'seen_recall'],
                'Q2_seen_recall_pct': 100 * means.loc['Q2', 'seen_recall'],
                'Q1_FPR_pct': 100 * means.loc['Q1', 'fpr'],
                'Q2_FPR_pct': 100 * means.loc['Q2', 'fpr'],
                'paired_ci95_low_pp': 100 * ci['ci95_low'],
                'paired_ci95_high_pp': 100 * ci['ci95_high']})
        comparison = pd.DataFrame(comparison_rows)
        comparison.to_csv(OUTPUT / 'family_comparison.csv', index=False)
        display(comparison.round(2))
    else:
        print('Validation only: excluded-family recall is intentionally unavailable.')

    archive = shutil.make_archive(str(OUTPUT) + '_bundle', 'zip', root_dir=OUTPUT)
    print('Results:', OUTPUT, flush=True)
    print('ZIP:', archive, flush=True)
    scratch.cleanup()

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped. Completed model evaluations are saved. Run the same command to resume.', flush=True)
        sys.exit(130)
