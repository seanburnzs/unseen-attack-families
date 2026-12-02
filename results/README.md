# Results

Everything here was written by the experiment scripts; none of it was edited by
hand. Each table in the paper maps to a file listed in the main README.

## Folders

| Folder | What it holds |
|---|---|
| `random_forest/` | Random Forest, all nine holdouts, Q1 and Q2, three seeds |
| `knn/` | KNN, all nine holdouts, Q1 and Q2 (the results in the paper) |
| `knn_original/` | The same experiment run with our teammate's original KNN script; `comparison_with_results_knn.csv` shows it matches `knn/` to within 0.06 percentage points |
| `cnn_bilstm/` | CNN–BiLSTM, all nine holdouts, Q1 and Q2, three seeds, with trained models |
| `svm_controls_analysis/svm/` | SVM, one folder per held-out family |
| `svm_controls_analysis/rf/` | Random Forest rerun that saves its test predictions, plus its all-family control (`NONE`) |
| `svm_controls_analysis/knn_control/`, `cnn_control/`, `svm_control/` | All-family controls: each model trained with every family included |
| `svm_controls_analysis/analysis/` | Cross-model comparisons, holdout penalty, extra metrics and the distribution-shift check |
| `logs/` | Console output from the KNN and CNN–BiLSTM runs |

## Common files

Most model folders contain some or all of these:

| File | Contents |
|---|---|
| `summary.csv` | **Start here.** Mean (and standard deviation across seeds) of unseen recall, seen recall, false-positive rate, accuracy, F1 and average precision for each family, Q1 and Q2 |
| `metrics.csv` | The same metrics for every individual run (family × Q1/Q2 × seed) |
| `paired_intervals.csv` | Q2 minus Q1 change in unseen recall, with its 95% bootstrap interval |
| `run.json` | The run's settings, package versions, file hashes and the hyperparameters chosen for each family |
| `timings.csv` | Training and prediction time for each run |
| `<Family>/` | Per-family detail: the validation choice and the saved scores for each run (`.npz`), which the verification scripts use; the CNN–BiLSTM folders also hold the trained models (`model.pt`) |
| Copies of `.py` and `.md` files | Snapshots of the code exactly as it was when that run started |

Metrics are fractions between 0 and 1 in these files; the paper shows them as
percentages. "Unseen recall" is the share of the held-out family's test attacks
that were flagged; "seen recall" is the same for the other eight families.
