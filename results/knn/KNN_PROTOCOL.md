# Reconstructed KNN experiment

This is a new implementation based on Sean's existing random_forest.py and the checkpoint deck. The original teammate's knn.py was not found. Preserve historical terminal outputs and label this run as reconstructed, not as recovered original evidence.

## Fixed settings

- Reuse the RF manifest and its prepared, grouped train/validation/test partitions. Validate all hashes and no feature-group overlap.
- Exclude each of nine attack families from training and validation; keep the full test set fixed. Q1 retains 42 predictors; Q2 physically removes sttl and ct_state_ttl, retaining 40.
- Fit OneHotEncoder(handle_unknown='ignore') on categorical proto/service/state and StandardScaler on numeric training fields only. Dense float64 encoding, brute-force Euclidean distances, 11 neighbours, four CPU threads. These are explicit reconstruction settings; the deck does not verify original KNN scaling. The old uniform-score increments of 1/11 suggest k=11 but do not prove the original setting.
- Compare uniform and distance weights using Q1 validation seen-attack recall at the validation normal 1% FPR target. Fixed order breaks ties. Share chosen weights with Q2, recalibrating its threshold separately. Use RF's higher 99th percentile and strict score > threshold.
- Execute Q1 and Q2 under labels 42,43,44. KNN has no random_state: these are real repeated deterministic executions on the same rows, not independent randomised models or alternative splits. Report exact equality/variation from saved predictions; zero repeat SD is not uncertainty about future data.
- Save full validation/test scores, decisions and source IDs for all 54 fits, fitted pipelines for seed label42, full-precision metrics, timings, summary mean/sample SD, and paired exact-vector group bootstrap intervals for Q2 minus Q1 unseen recall (1,000 draws, seed2026; same helper as RF). Intervals condition on the fixed split and do not correct for multiple families or different test FPRs.
- Choose settings from the RF protocol, slide design and existing method clues before new test evaluation. Compare to historical outputs for an audit only; do not tune parameters to match historical test results.

## Run and check

Use .venv-cnn/bin/python (also contains the pinned classical dependencies):

    python -m unittest test_knn.py
    python knn.py --family all --evaluate --output knn_results_20261110

The adjacent requirements-knn.txt records package versions. Existing output directories are not overwritten. To recover an interrupted identical run add --resume; the code and manifest hashes and configuration must match. Editing comments changes the file hash, so preserve the run's saved source for exact reconstruction.

Test timings include encoding and nearest-neighbour predictions; they depend on hardware, threading, batching and system load. The reconstructed dense implementation can run much faster than prior terminal timings, whose exact implementation/hardware is unknown.

## Completed evaluation (10 November 2026)

All 54 evaluations completed in knn_results_20261110. Three focused unit checks passed. Run `python verify_knn_results.py` to recompute the validation/test metrics and thresholds, check score equality across executions, reload all 18 saved pipelines, verify source/data hashes and recompute the nine paired intervals. The verification log and VERIFIED marker record successful completion.

Q2 reduced unseen recall in all nine families, and increased test FPR in eight (Fuzzers is the exception). The largest recall decline was Worms, 18.18 percentage points, based on 44 test attacks. Seven paired intervals were below zero; Backdoor spans zero and Shellcode reaches zero. These conditional, exploratory intervals are not independent evidence of deployment generalisation.

The largest absolute difference from historical logged unseen recall, seen recall or FPR was 0.0583 percentage points. Historical five-family block identities remain interpreted in command order; only the new run has directly verified family-labelled exports. See historical_comparison.csv for the audit. No parameters were changed to match historical test results.

The existing ML Report Draft Google Doc was updated with these new results and methodology; checkpoint slides were used as reference and left unchanged. CNN remains paused and its results missing. AI assisted implementation, tests, result checks and report editing; numerical results come from the local execution.
