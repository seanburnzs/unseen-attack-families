# CNN experiment protocol

This experiment adapts Peng, Wu and Xiao (2023), CBF-IDS, Applied Sciences 13(21), 11629, https://doi.org/10.3390/app132111629. It is not an exact reproduction or a claim of state-of-the-art performance. The existing local publisher PDF is the architecture source (Sections 3.2–3.4; Tables 5 and 7).

## Fixed before inspecting CNN test outcomes

- Reuse the verified manifest, grouped training/validation split and unchanged test set from the RF experiment. Exclude each of the nine families from training and validation. All model decisions use the remaining validation records.
- Q1 retains all 42 original predictors. Q2 removes the information in sttl and ct_state_ttl. Both use the same fitted training-only encoder and grid geometry: Q2 sets the two numeric positions to zero after scaling. This preserves every other feature position and model parameter shape. This differs from physically deleting columns in the classical pipelines and must be stated in the report.
- One-hot categorical encoding with unseen categories ignored; numeric min–max scaling fitted on scenario training data, with later values clipped to the training range. Order is proto/service/state one-hot columns followed by numeric fields in manifest order. Zero-pad to the smallest square with side at least eight. Do not fit categories or scale ranges on excluded-family, validation or test data.
- Three valid 2×2 ReLU convolutions with 64/128/256 channels; one 2×2 max pool; batch normalization; row-major flattened spatial positions as a sequence of 256-channel vectors; one bidirectional LSTM with 64 units in each direction; concatenate final directional states; dropout 0.5; one binary logit.
- Binary alpha-balanced focal loss, gamma 2 and alpha_attack 0.25 (alpha_normal 0.75). This is a documented binary adaptation of the paper, not family-specific weighting. It cannot specifically upweight a family absent from training.
- Adam learning rate 0.001; batch 512; gradient norm clipping at 5; maximum 50 epochs; early stopping after five epochs without a higher validation seen-attack recall at the validation normal 1% FPR threshold. Break equal-recall ties using lower validation binary cross entropy. Restore the best epoch. No test-driven architecture search. Batch size, clipping and early stopping are implementation adaptations; the paper used batch 32 and 50 epochs.
- Seeds 42,43,44 for initialisation and shuffled training batches, matched across Q1/Q2. One fixed architecture and learning rate. Calibration uses the 99th percentile with method higher and a strict greater-than decision, exactly as RF. All 54 fits must complete for nine-family claims.
- Report unseen recall, seen recall, actual test FPR, mean/sample SD, paired grouped bootstrap intervals for Q2−Q1 (same RF helper; 1,000 draws, seed 2026), binary F1, accuracy, average precision, ROC AUC, precision, attack recall, confusion counts and timing.
- Save model weights, preprocessor, column names, per-epoch curves, validation/test scores and identities, metrics, hashes, versions and per-fit timing. MPS may exhibit numerical nondeterminism; seeds do not guarantee bitwise reproducibility.
- A validation-only two-epoch Fuzzers pilot checks execution/time without inspecting CNN test outcomes. It is not a result or a basis for claims about effectiveness.

## Interpretation

The BiLSTM sequence indexes transformed feature positions, not chronological flows. Do not claim temporal generalisation. A square feature arrangement is arbitrary; order sensitivity and the difference between zero-slot ablation and physical deletion are limitations. Published multiclass accuracy is not directly comparable with our excluded-family binary protocol. A focal-loss benefit requires an additional same-architecture loss ablation; this experiment alone cannot establish it. Higher recall at a higher test FPR is not an improvement at equal false-alarm cost.

## Reproduction

Use the adjacent .venv-cnn environment and requirements-cnn.txt. The completed run used `python cnn_bilstm.py --families all --seeds 42,43,44 --evaluate --output cnn_results_20261110`. Use a new output directory for a fresh reproduction. For an interrupted identical run add --resume with the same output and arguments; completed fits are reused only after code, data and configuration hash checks. Output directories are otherwise never overwritten.

## Verified evaluation

All 54 fits in `cnn_results_20261110` completed and passed independent verification. `verify_cnn_results.py` recomputes validation/test metrics and paired intervals, checks source/data hashes and training-only preprocessing, and reloads all checkpoints against every saved test score (absolute tolerance 1e-5). The six protocol unit tests are in `test_cnn_protocol.py`.

After verification, `summarize_cnn.py`, `compare_models.py` and `build_cnn_findings.py` generate the reporting CSV/JSON, descriptive cross-model comparison and `FINDINGS.md`. Their default destination is the verified run above. `COMPLETE` records execution completion; `VERIFIED` is written only after all verification assertions pass. Hardware and timing boundaries are recorded separately in `hardware.json`.

Withholding the two inputs increased mean unseen recall in four families, decreased it in two and left three unchanged; mean test FPR increased in eight. Shellcode Q1 showed substantial training-seed variation (18.09 percentage-point sample SD). These findings do not establish an overall winner or an equal-cost benefit from feature removal. Earlier partial results remain separate.
