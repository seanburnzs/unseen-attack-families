# CNN–BiLSTM findings

Completed and verified nine family holdouts × two feature settings × three training seeds (54 fits). The grouped partitions and test records match the classical-model experiments.

Withholding the two TTL inputs increased mean unseen recall in 4 families, decreased it in 2 and left 3 unchanged. Test FPR increased in 8 families. These are paired changes within this pipeline, not evidence of superiority at an equal false-alarm cost.

## Results

Recall values below are mean ± sample standard deviation across three training seeds. FPR values are seed means. Differences are calculated before rounding.

| Family | Q1 unseen recall % | Q2 unseen recall % | Change pp | Test FPR %, Q1 / Q2 |
|---|---:|---:|---:|---:|
| Analysis | 99.85 ± 0.00 | 99.85 ± 0.00 | +0.00 | 1.51 / 1.97 |
| Backdoor | 93.71 ± 0.69 | 94.63 ± 0.43 | +0.91 | 1.77 / 1.97 |
| DoS | 88.97 ± 2.28 | 89.78 ± 0.73 | +0.81 | 1.56 / 2.06 |
| Exploits | 70.98 ± 4.47 | 74.13 ± 3.20 | +3.15 | 1.93 / 2.13 |
| Fuzzers | 27.32 ± 0.16 | 27.13 ± 0.90 | -0.19 | 2.33 / 2.10 |
| Generic | 98.97 ± 0.04 | 96.66 ± 2.10 | -2.32 | 1.79 / 2.05 |
| Reconnaissance | 23.84 ± 0.02 | 23.84 ± 0.14 | +0.00 | 1.51 / 1.52 |
| Shellcode | 21.08 ± 18.09 | 24.51 ± 2.91 | +3.44 | 1.90 / 1.95 |
| Worms | 77.27 ± 0.00 | 77.27 ± 0.00 | +0.00 | 1.80 / 1.96 |

## Interpretation and limits

The paired group-bootstrap intervals exclude zero for 5 of nine families. These exploratory intervals condition on the fitted models and fixed split; they do not cover new networks, alternative training samples or multiple-comparison correction.

This is a binary adaptation of [CBF-IDS (Peng et al., 2023)](https://doi.org/10.3390/app132111629), not an exact reproduction of its published multiclass experiment. The BiLSTM reads feature-grid positions, not time-ordered flows. Q2 masks the two TTL positions; classical pipelines physically delete them. Preprocessing uses training-only min–max scaling and one-hot encoding. Focal-loss benefits and temporal generalisation are not established by this experiment.

Training used 8–47 epochs per fit, with validation-based early stopping. Total recorded fitting time was 3.08 hours; inference time is recorded separately. Hardware and timing boundaries are in hardware.json; settings and software versions are in run.json.

## Remaining work

SVM Worms, all-family training controls and external validation remain separate gaps. No additional architecture, loss or threshold was selected using these test outcomes. Full metrics, seed variation, paired intervals, saved checkpoints and a descriptive cross-model comparison are included in this results folder.
