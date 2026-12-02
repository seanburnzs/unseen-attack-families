#!/usr/bin/env python3
"""Run an existing model script as an all-family control (nothing held out).

The model scripts exclude a family with attack_cat.ne(family). Passing the
sentinel family 'NONE' excludes nothing; this wrapper only lets the scripts
accept that name and skips the Q2-minus-Q1 held-out interval, which has no
held-out rows. Model code, settings, seeds and thresholds are unchanged.
Run: python run_controls.py knn --family NONE --evaluate --output results/svm_controls_analysis/knn_control
     python run_controls.py cnn_bilstm --families NONE --evaluate --output results/svm_controls_analysis/cnn_control
"""
import importlib, sys
import random_forest as rf

_load = rf.load_data


def load_data(root):
    manifest, data, meta = _load(root)
    manifest = dict(manifest, families=list(manifest['families']) + ['NONE'])
    return manifest, data, meta


def paired_interval(meta, first, second, family, **kw):
    if family == 'NONE':
        return dict(family='NONE', note='all-family control: no held-out family, no interval')
    return rf.paired_interval(meta, first, second, family, **kw)


if __name__ == '__main__':
    name = sys.argv[1]
    module = importlib.import_module(name)
    module.load_data = load_data
    module.paired_interval = paired_interval
    sys.argv = [f'{name}.py'] + sys.argv[2:]
    module.main()
