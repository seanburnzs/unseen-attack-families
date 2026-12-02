# KNN experiment protocol

`knn.py` produced the KNN results in the paper (`results/knn/`). We wrote it
when our teammate's original KNN script could not be found, copying the settings
from the earlier output and the Random Forest pipeline. The original script was
later recovered and is included as `knn_original.py`. It uses the same settings,
and rerunning it reproduces our results to within 0.06 percentage points (see
"Check against the original script" below).

## Settings

- **Data.** The same prepared partitions as every other model (`data/`), with
  their hashes checked before running. Each of the nine attack families is
  removed from training and validation in turn; the test set never changes.
- **Q1 / Q2.** Q1 uses all 42 predictors. Q2 deletes `sttl` and `ct_state_ttl`,
  leaving 40.
- **Pipeline.** One-hot encoding for `proto`, `service` and `state` (unknown
  categories ignored) and StandardScaler for numeric features, both fitted on the
  training rows only. 11 neighbours, Euclidean distance, brute-force search.
- **Selection.** Uniform and distance weighting are compared on Q1 validation
  recall of the families present, at the 1% validation false-positive threshold.
  Distance weighting won for all nine families. The choice is reused for Q2.
- **Threshold.** The 99th percentile of scores on normal validation traffic
  (`method='higher'`); a flow is flagged only if its score is strictly above it.
- **Repeats.** Each configuration runs three times, labelled 42, 43 and 44 to
  match the other models. KNN has no randomness, so the three runs are identical;
  this checks repeatability, not uncertainty.
- **Intervals.** Paired bootstrap of exact-duplicate groups for the Q2 − Q1
  change in unseen recall (1,000 resamples, seed 2026), as for Random Forest.

## Run and check

    python -m unittest test_knn.py
    python knn.py --family all --evaluate --output <new folder>
    python verify_knn_results.py

The verification script recomputes every metric, threshold and paired interval
from the saved scores in `results/knn/` and checks the code and data hashes. It
also reloads the 18 fitted pipelines when they are present; they contain the
whole training set, so they are not stored in this repository.

## Check against the original script

`knn_original.py` was run on all nine families (`results/knn_original/`) with
the same data, seeds and 1% target. Results:

- It selected distance weighting for every family, as `knn.py` did.
- Across all 54 runs, unseen recall, seen recall and false-positive rate differ
  from `results/knn/` by at most 0.058 percentage points. Fuzzers is identical.
- Seven of the nine Q2 − Q1 intervals are identical; Generic and Reconnaissance
  move by at most 0.09 percentage points.

The small differences come from how tied neighbour distances are resolved: the
original passes sparse input to scikit-learn's automatic neighbour search, while
`knn.py` uses dense input and brute-force search. The per-run comparison is in
`results/knn_original/comparison_with_results_knn.csv`.

## Results summary

Removing the two TTL features lowered unseen recall in all nine families and
raised the test false-positive rate in eight (Fuzzers is the exception). The
largest drop was Worms, 18.18 percentage points, from only 44 test attacks.
Seven paired intervals lie below zero; Backdoor spans zero and Shellcode reaches
zero.
