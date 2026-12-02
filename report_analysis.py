#!/usr/bin/env python3
"""Analyses added for the final report (run after results/svm_controls_analysis jobs).

1. Cross-model paired bootstrap: unseen recall of model A minus model B on the
   same held-out test attacks (Q1, predictions averaged over seeds).
2. Holdout penalty: recall on family F when F was seen in training (all-family
   control) minus recall on F when F was held out, same test rows, paired.
3. Threshold-free and standard metrics: average precision, F1, accuracy.
4. Distribution shift: mean 1-D Wasserstein distance (standardised numeric
   features) between each held-out family's test attacks and the training
   attacks of the other families, compared with unseen recall.
All bootstraps resample exact-vector groups, 1,000 repeats, seed 2026, as in
random_forest.paired_interval.
Run: python strengthen_analysis.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance, spearmanr
from random_forest import load_data, CATEGORICAL

ROOT = Path(__file__).parent
OUT = ROOT / 'results/svm_controls_analysis' / 'analysis'
SEEDS = [42, 43, 44]


def boot(meta, mask, diff, seed=2026, repeats=1000):
    groups, _ = pd.factorize(meta.loc[mask, 'feature_group'])
    sums = np.bincount(groups, weights=diff[mask]); counts = np.bincount(groups)
    rng = np.random.default_rng(seed); s = []
    for _ in range(repeats):
        c = rng.integers(0, len(counts), len(counts)); s.append(sums[c].sum() / counts[c].sum())
    return float(diff[mask].mean()), float(np.quantile(s, .025)), float(np.quantile(s, .975))


def load_preds(model, family, question, source_ids):
    """Mean binary prediction over available seeds, aligned to test source_id order."""
    paths = {
        'RF': [ROOT / f'results/svm_controls_analysis/rf/{family}/{question}_{s}_test.npz' for s in SEEDS],
        'KNN': [ROOT / f'results/knn/{family}/{question}_{s}/test.npz' for s in SEEDS],
        'CNN': [ROOT / f'results/cnn_bilstm/{family}/{question}_{s}/predictions.npz' for s in SEEDS],
        'KNN_control': [ROOT / f'results/svm_controls_analysis/knn_control/NONE/{question}_{s}/test.npz' for s in SEEDS],
        'CNN_control': [ROOT / f'results/svm_controls_analysis/cnn_control/NONE/{question}_{s}/predictions.npz' for s in SEEDS],
        'RF_control': [ROOT / f'results/svm_controls_analysis/rf/NONE/{question}_{s}_test.npz' for s in SEEDS],
    }.get(model)
    if model in ('SVM', 'SVM_control'):
        folder = 'svm_control' if model == 'SVM_control' else f'svm/{family}'
        jobs = sorted((ROOT / f'results/svm_controls_analysis/{folder}/jobs').glob('*.npz'))
        out = []
        for j in jobs:
            z = np.load(j, allow_pickle=False); payload = json.loads(z['payload'].item())
            if payload.get('key', [None, None])[:2] == [family, question] and z['prediction'].size:
                out.append(z['prediction'].astype(float))
        return np.mean(out, axis=0) if out else None
    arrs = []
    for p in paths:
        if not p.exists(): continue
        z = np.load(p, allow_pickle=True)
        pred = z['prediction'].astype(float)
        if 'source_id' in z.files:
            order = pd.Series(np.arange(len(z['source_id'])), index=z['source_id']).loc[source_ids].to_numpy()
            pred = pred[order]
        arrs.append(pred)
    return np.mean(arrs, axis=0) if arrs else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, data, meta = load_data(ROOT / 'data')
    test = meta['test'].reset_index(drop=True); sid = test.source_id.to_numpy()
    fams = manifest['families']; models = ['RF', 'SVM', 'KNN', 'CNN']
    # 1. Cross-model comparisons on unseen recall (Q1).
    cross = []
    for f in fams:
        mask = test.attack_cat.eq(f).to_numpy()
        preds = {m: load_preds(m, f, 'Q1', sid) for m in models}
        for a, b in [('CNN', 'RF'), ('CNN', 'SVM'), ('CNN', 'KNN'), ('RF', 'SVM'), ('RF', 'KNN')]:
            if preds[a] is None or preds[b] is None: continue
            d, lo, hi = boot(test, mask, preds[a] - preds[b])
            cross.append(dict(family=f, comparison=f'{a} - {b}', diff_pp=100 * d, ci_low_pp=100 * lo, ci_high_pp=100 * hi,
                              a_recall=100 * preds[a][mask].mean(), b_recall=100 * preds[b][mask].mean()))
    pd.DataFrame(cross).to_csv(OUT / 'cross_model_unseen_recall.csv', index=False)
    # 2. Holdout penalty: control recall on F minus held-out recall on F.
    pen = []
    for m in ['RF', 'SVM', 'KNN', 'CNN']:
        for q in ['Q1', 'Q2']:
            ctrl = load_preds(f'{m}_control', 'NONE', q, sid)
            if ctrl is None: continue
            normal = test.attack_cat.eq('Normal').to_numpy()
            for f in fams:
                held = load_preds(m, f, q, sid)
                if held is None: continue
                mask = test.attack_cat.eq(f).to_numpy()
                d, lo, hi = boot(test, mask, ctrl - held)
                pen.append(dict(model=m, question=q, family=f, seen_recall_pp=100 * ctrl[mask].mean(),
                                unseen_recall_pp=100 * held[mask].mean(), penalty_pp=100 * d,
                                ci_low_pp=100 * lo, ci_high_pp=100 * hi, control_fpr_pp=100 * ctrl[normal].mean()))
    pd.DataFrame(pen).to_csv(OUT / 'holdout_penalty.csv', index=False)
    # 3. Standard metrics from each run's metrics file (test split, mean over seeds).
    srcs = {'RF': ROOT / 'results/svm_controls_analysis/rf/metrics.csv', 'KNN': ROOT / 'results/knn/metrics.csv',
            'CNN': ROOT / 'results/cnn_bilstm/metrics.csv'}
    frames = []
    for m, p in srcs.items():
        if p.exists():
            d = pd.read_csv(p); frames.append(d.assign(model=m))
    svm = [pd.read_csv(p).assign(model='SVM') for p in (ROOT / 'results/svm_controls_analysis/svm').glob('*/metrics.csv')]
    frames += svm
    allm = pd.concat(frames, ignore_index=True)
    allm = allm[(allm.split == 'test') & (allm.family != 'NONE')]
    cols = ['average_precision', 'binary_f1', 'accuracy', 'fpr', 'unseen_recall', 'seen_recall']
    summ = allm.groupby(['model', 'family', 'question'])[cols].mean().reset_index()
    summ.to_csv(OUT / 'standard_metrics.csv', index=False)
    # 4. Distribution shift vs seen attacks (standardised numeric features, training statistics).
    num = [c for c in manifest['features'] if c not in CATEGORICAL]
    tr, trm = data['train'], meta['train']
    mu, sd = tr[num].mean(), tr[num].std().replace(0, 1)
    z_tr = (tr[num] - mu) / sd; z_te = (data['test'][num] - mu) / sd
    shift = []
    for f in fams:
        held = z_te[meta['test'].attack_cat.eq(f).to_numpy()]
        seen = z_tr[(trm.attack_cat.ne(f) & trm.attack_cat.ne('Normal')).to_numpy()]
        normal = z_tr[trm.attack_cat.eq('Normal').to_numpy()]
        rng = np.random.default_rng(0)
        def sub(x): return x.iloc[rng.choice(len(x), min(len(x), 20000), replace=False)]
        h, s, n = sub(held), sub(seen), sub(normal)
        wd_seen = np.mean([wasserstein_distance(h[c], s[c]) for c in num])
        wd_norm = np.mean([wasserstein_distance(h[c], n[c]) for c in num])
        shift.append(dict(family=f, wd_to_seen_attacks=wd_seen, wd_to_normal=wd_norm, ratio_seen_over_normal=wd_seen / wd_norm))
    shift = pd.DataFrame(shift)
    q1 = summ[summ.question == 'Q1'].pivot(index='family', columns='model', values='unseen_recall')
    shift = shift.merge(q1.add_prefix('unseen_recall_').reset_index(), on='family', how='left')
    shift.to_csv(OUT / 'distribution_shift.csv', index=False)
    corr = {m: spearmanr(shift['ratio_seen_over_normal'], shift[f'unseen_recall_{m}'], nan_policy='omit')
            for m in models if f'unseen_recall_{m}' in shift}
    (OUT / 'distribution_shift_spearman.json').write_text(json.dumps(
        {m: dict(rho=float(r.statistic), p=float(r.pvalue)) for m, r in corr.items()}, indent=2))
    print('done')


if __name__ == '__main__':
    main()
