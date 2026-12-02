# Reproducibility notes

These notes list everything needed to rerun the experiments in the paper and get
the same numbers: environment, data, seeds, configurations, the settings each
model selected, and how to check the outputs.

## Environment

| Item | Version |
|---|---|
| Python | 3.12.14 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.7.2 |
| SciPy | 1.18.1 |
| PyTorch | 2.15.0 (CNN–BiLSTM only) |
| OS | macOS 27.2, arm64 |
| Hardware | Apple M4 Max, 36 GiB unified memory |

`requirements-cnn.txt` pins every package; `requirements-knn.txt` is the same
list. The CNN–BiLSTM was trained on the Apple GPU (`--device mps`); use
`--device cpu` elsewhere. CPU and other GPUs can change the last digits of the
CNN results, because floating-point operations run in a different order.

## Data

1. Download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from
   https://research.unsw.edu.au/projects/unsw-nb15-dataset (academic-use terms).
2. Run `python prepare_data.py --source <download folder>`.

The script checks the source files against the SHA-256 hashes in
`data/manifest.json`, rebuilds every file in `data/`, and then checks each output
against the manifest. It finishes with "All prepared files match" only if the
partitions are byte-for-byte identical to the ones used in the paper.

| Partition | Rows |
|---|---|
| Train (after removing 10,282 rows that duplicate test inputs) | 131,651 |
| Validation | 33,408 |
| Test (official, unchanged) | 82,332 |

Every experiment script also verifies these hashes before it runs.

## Seeds

| What | Seed(s) |
|---|---|
| Train/validation group split | 42 (`numpy.random.default_rng`) |
| Random Forest | 42, 43, 44 |
| SVM | 42 (one fit; `random_state` does not change an SVC with `probability=False`) |
| KNN | Labelled 42, 43, 44 for consistency; KNN has no randomness, so all three runs are identical |
| CNN–BiLSTM | 42, 43, 44 (weight initialisation and batch order) |
| Bootstrap intervals | 2026, 1,000 resamples of exact-vector groups |

## Shared protocol

- **Holdouts.** Nine runs per model, one per attack family. The held-out family is
  removed from training and validation; the test set is never changed. The family
  name `NONE` removes nothing and gives the all-family control.
- **Q1 / Q2.** Q1 uses all 42 predictors. Q2 drops `sttl` and `ct_state_ttl`
  (RF, SVM and KNN delete the columns; the CNN–BiLSTM sets their positions to zero).
- **Threshold.** Each fitted model gets its own threshold: the 99th percentile of
  its scores on normal validation traffic (`method='higher'`); a flow is flagged
  only if its score is strictly above it. This targets 1% FPR on validation, not on test.
- **Model selection.** Candidates are compared on validation recall of the
  families that are present, at that threshold. The held-out family and the test
  set are never used. The Q1 choice is reused for Q2.

## Model configurations and selected settings

| Model | Fixed settings | Candidates | Selected |
|---|---|---|---|
| Random Forest | 200 trees, `class_weight='balanced_subsample'`, one-hot `proto`/`service`/`state`, no scaling | depth 20 + min leaf 2; unlimited depth + min leaf 1 | Depth 20 / leaf 2 for Analysis, Backdoor, Shellcode; unlimited / leaf 1 for the other six |
| SVM | RBF kernel, `gamma='scale'`, balanced class weights, `probability=False`, StandardScaler on numeric features, scores from `decision_function` | C = 1, 10 | C = 10 for Fuzzers and Reconnaissance; C = 1 for the other seven |
| KNN | k = 11, Euclidean distance, brute-force search, StandardScaler on numeric features | uniform or distance weighting | Distance weighting for all nine families |
| CNN–BiLSTM | Conv 64/128/256 (2×2), 2×2 max pooling, batch norm, BiLSTM 64 per direction, dropout 0.5; focal loss (γ = 2, α = 0.25 attack / 0.75 normal); Adam 0.001; batch 512; gradient clipping 5; MinMaxScaler with clipping | — | At most 50 epochs, early stopping after 5 epochs without a better validation checkpoint |

Each result folder's `run.json` records the arguments, package versions, script
hash and the selection made for every family.

## Running everything

These are the exact commands that produced each results folder. Run them from the
project folder. Output folders are never overwritten, so to rerun one, give it a
new `--output` folder.

| Results folder | Command |
|---|---|
| `results/random_forest/` | `python random_forest.py --family all --evaluate --output results/random_forest` |
| `results/knn/` | `python knn.py --family all --evaluate --output results/knn` |
| `results/cnn_bilstm/` | `python cnn_bilstm.py --families all --seeds 42,43,44 --evaluate --output results/cnn_bilstm` |
| `results/svm_controls_analysis/svm/<Family>/` | `python svm_mac.py --data results/svm_controls_analysis/data.zip --output results/svm_controls_analysis/svm/<Family> --families <Family>` |
| `results/svm_controls_analysis/rf/` | `python rf_predictions.py --output results/svm_controls_analysis/rf --families all,NONE` |
| `results/svm_controls_analysis/knn_control/` | `python run_controls.py knn --family NONE --evaluate --output results/svm_controls_analysis/knn_control` |
| `results/svm_controls_analysis/cnn_control/` | `python run_controls.py cnn_bilstm --families NONE --evaluate --output results/svm_controls_analysis/cnn_control` |
| `results/svm_controls_analysis/svm_control/` | `python svm_control.py --data results/svm_controls_analysis/data.zip --output results/svm_controls_analysis/svm_control --families NONE` |
| `results/svm_controls_analysis/analysis/` | `python report_analysis.py` (after all of the above) |

The SVM scripts read `data.zip`, a zip of the `data/` folder
(`zip -r results/svm_controls_analysis/data.zip data`).
`results/svm_controls_analysis/launch.sh` starts the SVM, Random Forest and
all-family control runs in parallel (set `PY` to choose the Python interpreter).

Recorded run time on the hardware above: the 54 CNN–BiLSTM fits took 3.08 hours
in total (59–563 s each). Per-fit times for every model are saved in each result
folder's `timings.csv`.

## Checking the results

    python -m unittest test_knn.py test_cnn_protocol.py
    python verify_knn_results.py
    python verify_cnn_results.py

The verification scripts recompute every metric and paired interval from the
saved scores. The CNN check also reloads all 54 checkpoints and confirms they
produce the saved test scores. The README maps each table in the paper to the
file it comes from.

## Known limits on exact reproduction

- KNN results come from `knn.py`, which we wrote before our teammate's original
  script was recovered. The original (`knn_original.py`, run in
  `results/knn_original/`) uses the same settings and reproduces every KNN
  result to within 0.06 percentage points; see `KNN_PROTOCOL.md`.
- The SVM results come from the supplied script `svm_mac.py`
  (SHA-256 `e06b6953…`). Rerunning it on 20 November 2026 reproduced the earlier
  eight-family results exactly and added Worms.
- All results use one fixed split. They do not measure variation across
  different train/validation splits.
