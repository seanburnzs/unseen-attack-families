# Detecting Unseen Attack Families on UNSW-NB15

Yujin Sho, Fude Ding and Sean Burns · CS6501 Machine Learning and Applications,
University of Limerick

Code and results for our course project paper. We test whether network intrusion
detectors can catch an attack family they never saw during training:

- **Q1.** If one of the nine UNSW-NB15 attack families is left out of training,
  how much of it do Random Forest, SVM, KNN and a CNN–BiLSTM still detect?
- **Q2.** Earlier work removed two TTL features (`sttl`, `ct_state_ttl`). Does
  removing them help on unseen attacks?

Every model is set to flag about 1% of normal validation traffic, so detection is
always reported together with its false-alarm rate.

**Main findings.** Some families (Analysis, Backdoor, DoS, Worms) are caught about
as well unseen as seen. Exploits, Generic and Reconnaissance are missed mainly
because they are new. Fuzzers is hard to detect even when it is in training.
Removing the two TTL features does not reliably help, and usually raises false
alarms.

## Repository map

```
.
├── README.md                 start here
├── LICENSE                   MIT licence for our code
├── REPRODUCIBILITY.md        environment, seeds, chosen settings, run times
├── AI_ASSISTANCE_LOG.md      where and how we used generative AI
├── KNN_PROTOCOL.md           KNN set-up in detail
├── CNN_PROTOCOL.md           CNN–BiLSTM set-up in detail
├── requirements-cnn.txt      pinned Python packages (all models)
│
├── prepare_data.py           builds data/ from the official UNSW-NB15 files
├── data/                     manifest (file hashes, split rules) and split counts
│
├── random_forest.py          Random Forest experiment
├── svm_mac.py                SVM experiment
├── knn.py                    KNN experiment
├── knn_original.py           our teammate's original KNN script, used as a check
├── cnn_bilstm.py             CNN–BiLSTM experiment
├── rf_predictions.py         Random Forest rerun that also saves predictions
├── run_controls.py           all-family control runs (KNN, CNN–BiLSTM)
├── svm_control.py            all-family control run (SVM)
├── report_analysis.py        cross-model comparisons used in the paper
│
├── verify_knn_results.py     recomputes every KNN number from saved scores
├── verify_cnn_results.py     recomputes every CNN number and reloads the models
├── test_knn.py               unit tests
├── test_cnn_protocol.py      unit tests
│
└── results/                  outputs behind every table in the paper
    ├── random_forest/
    ├── knn/
    ├── knn_original/            rerun of the original KNN script, compared with knn/
    ├── cnn_bilstm/
    ├── svm_controls_analysis/   SVM runs, all-family controls, cross-model analysis
    └── logs/
```

`results/README.md` explains what each results folder and file contains.

## Quick start

**1. Install Python 3.12 and the packages.**

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-cnn.txt

**2. Get the data.** UNSW-NB15 may not be redistributed, so it is not included.
Download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the
[UNSW-NB15 dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset),
then run:

    python prepare_data.py --source <folder with the two CSVs>

This rebuilds `data/` and checks every file against the hashes in
`data/manifest.json`, so you get exactly the partitions we used.

**3. Check our results without retraining** (about a minute each).

    python -m unittest test_knn.py test_cnn_protocol.py
    python verify_knn_results.py
    python verify_cnn_results.py

The verification scripts recompute the metrics and confidence intervals from the
saved test scores in `results/`. The CNN check also reloads all 54 trained
models. The fitted KNN models contain the whole training set, so they are not
stored here; the KNN check skips that one step unless you rerun KNN first.

**4. Rerun an experiment (optional).** Each command runs all nine holdouts:

| Model | Command |
|---|---|
| Random Forest | `python random_forest.py --family all --evaluate --output <new folder>` |
| SVM | `python svm_mac.py --data data.zip --output <new folder> --families <Family>` |
| KNN | `python knn.py --family all --evaluate --output <new folder>` |
| CNN–BiLSTM | `python cnn_bilstm.py --families all --evaluate --output <new folder>` |

- Use a new output folder each time; the scripts never overwrite results.
- `NONE` as the family trains with every family included (the all-family control).
- The SVM reads the data as a zip: create it with `zip -r data.zip data`.
- The CNN–BiLSTM ran on Apple's GPU (`--device mps`); use `--device cpu` elsewhere.

The exact command behind every results folder is listed in `REPRODUCIBILITY.md`.

## How the experiment works

1. Start from the official training (175,341 rows) and test (82,332 rows) files.
2. Remove the 10,282 training rows that also appear in the test file, then split
   the rest into training (131,651) and validation (33,408), keeping exact
   duplicates together.
3. For each attack family, remove it from training and validation but keep it in
   the test set. This measures recall on the unseen family and on the seen ones.
4. Set each model's threshold so 1% of normal validation traffic is flagged,
   choose settings on validation data only, then evaluate once on the test set.
5. Repeat without `sttl` and `ct_state_ttl` (Q2), and once with no family removed
   (the all-family control).
6. Compare results with paired bootstrap intervals (1,000 resamples, seed 2026).

## Where each table in the paper comes from

| Paper | File |
|---|---|
| Table II, partition counts | `data/split_counts.csv` |
| Tables III–IV, Random Forest | `results/random_forest/summary.csv` |
| Tables V–VI, SVM | `results/svm_controls_analysis/svm/<Family>/summary.csv` |
| Tables VII–IX, KNN | `results/knn/summary.csv`, `results/knn/paired_intervals.csv` |
| Tables X–XI, Random Forest intervals and seed spread | `results/random_forest/run.json`, `results/random_forest/summary.csv` |
| Tables XII–XIV, CNN–BiLSTM | `results/cnn_bilstm/summary.csv`, `results/cnn_bilstm/paired_intervals.csv` |
| Table XV, recall when seen vs. held out | `results/svm_controls_analysis/analysis/holdout_penalty.csv` |
| Table XVI, CNN–BiLSTM vs. Random Forest | `results/svm_controls_analysis/analysis/cross_model_unseen_recall.csv` and `standard_metrics.csv` |
| Distribution-shift check (Section V-G) | `results/svm_controls_analysis/analysis/distribution_shift.csv` |

## Licence

The code is released under the MIT licence (see `LICENSE`). The licence covers
our code and results only, not the dataset. UNSW-NB15 is used under its
academic-use terms. Please cite: N. Moustafa and
J. Slay, "UNSW-NB15: A comprehensive data set for network intrusion detection
systems," MilCIS, 2015.
