#!/usr/bin/env python3
"""Rerun the Random Forest protocol and save test predictions.

Same settings, selection rule and seeds as random_forest.py. Adds:
  * saved test scores and predictions per (family, question, seed), so RF can
    enter cross-model paired comparisons;
  * an all-family control (--families NONE): nothing is excluded, so each
    family's recall when seen in training can be compared with its recall when
    held out.
Run: python rf_predictions.py --output results/svm_controls_analysis/rf --families all,NONE
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from random_forest import load_data, pipeline, threshold_for_fpr, metrics, sha256, ABLATE

CANDIDATES = [(20, 2), (None, 1)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path(__file__).parent / 'data')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--families', default='all,NONE')
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--trees', type=int, default=200)
    p.add_argument('--jobs', type=int, default=4)
    args = p.parse_args()
    manifest, data, meta = load_data(args.data)
    families = []
    for f in args.families.split(','):
        families += manifest['families'] if f == 'all' else [f]
    assert set(families) <= set(manifest['families']) | {'NONE'}
    seeds = [int(s) for s in args.seeds.split(',')]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'run.json').write_text(json.dumps(dict(
        args={k: str(v) for k, v in vars(args).items()}, families=families, seeds=seeds,
        script_sha256=sha256(Path(__file__)), helper_sha256=sha256(Path(__file__).with_name('random_forest.py')),
        manifest_sha256=sha256(args.data / 'manifest.json')), indent=2))
    rows, selections = [], []
    for family in families:
        # 'NONE' matches no attack category, so nothing is excluded (all-family control).
        tm = meta['train'].attack_cat.ne(family); vmask = meta['validation'].attack_cat.ne(family)
        tr, va, vm = data['train'].loc[tm], data['validation'].loc[vmask], meta['validation'].loc[vmask]
        fdir = args.output / family; fdir.mkdir(exist_ok=True)
        if (fdir / 'COMPLETE').exists():
            rows += json.loads((fdir / 'COMPLETE').read_text()); continue
        candidates = []
        for depth, leaf in CANDIDATES:
            m = pipeline(manifest['features'], seeds[0], args.trees, args.jobs, depth, leaf)
            m.fit(tr[manifest['features']], tr.label)
            pv = m.predict_proba(va[manifest['features']])[:, 1]
            th = threshold_for_fpr(pv, vm.attack_cat.eq('Normal'), .01)
            candidates.append((metrics(va.label, pv, vm.attack_cat, th, family)['seen_recall'], depth, leaf))
        _, depth, leaf = max(candidates, key=lambda c: c[0])
        selections.append(dict(family=family, max_depth=depth, min_samples_leaf=leaf, candidates=candidates))
        local = []
        for question in ('Q1', 'Q2'):
            features = [c for c in manifest['features'] if question == 'Q1' or c not in ABLATE]
            for seed in seeds:
                t0 = time.perf_counter()
                m = pipeline(features, seed, args.trees, args.jobs, depth, leaf)
                m.fit(tr[features], tr.label)
                pv = m.predict_proba(va[features])[:, 1]
                th = threshold_for_fpr(pv, vm.attack_cat.eq('Normal'), .01)
                pt = m.predict_proba(data['test'][features])[:, 1]
                for split, lab, cat, prob in [('validation', va.label, vm.attack_cat, pv),
                                              ('test', data['test'].label, meta['test'].attack_cat, pt)]:
                    local.append(dict(family=family, question=question, seed=seed, split=split,
                                      **metrics(lab, prob, cat, th, family)))
                np.savez_compressed(fdir / f'{question}_{seed}_test.npz', score=pt,
                                    prediction=(pt > th).astype(np.uint8), source_id=meta['test'].source_id.to_numpy())
                print(f'COMPLETE RF {family} {question} {seed} {time.perf_counter()-t0:.1f}s', flush=True)
        (fdir / 'COMPLETE').write_text(json.dumps(local))
        rows += local
        pd.DataFrame(rows).to_csv(args.output / 'metrics.csv', index=False)
        (args.output / 'selections.json').write_text(json.dumps(selections, indent=2))
    pd.DataFrame(rows).to_csv(args.output / 'metrics.csv', index=False)
    (args.output / 'DONE').write_text('ok')


if __name__ == '__main__':
    main()
