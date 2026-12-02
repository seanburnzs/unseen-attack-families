#!/bin/zsh
# Launches the strengthening runs in parallel. Each run writes to its own folder.
cd "$(dirname "$0")/../.."   # run from the repository root
PY=${PY:-python}
OUT=results/svm_controls_analysis
export PYTHONUNBUFFERED=1

# SVM: one process per family (SVC is single-threaded), predictions saved per job.
for fam in Worms Analysis Backdoor DoS Exploits Fuzzers Generic Reconnaissance Shellcode; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup $PY svm_mac.py \
    --data $OUT/data.zip --output $OUT/svm/$fam --families $fam > $OUT/logs/svm_$fam.log 2>&1 &
done

# Random Forest: all nine holdouts with saved predictions, plus the all-family control.
nohup $PY rf_predictions.py --output $OUT/rf --families all,NONE --jobs 2 > $OUT/logs/rf.log 2>&1 &

# KNN all-family control.
nohup $PY run_controls.py knn --family NONE --evaluate --jobs 2 --output $OUT/knn_control > $OUT/logs/knn_control.log 2>&1 &

# CNN-BiLSTM all-family control on the GPU (MPS).
nohup $PY run_controls.py cnn_bilstm --families NONE --evaluate --output $OUT/cnn_control > $OUT/logs/cnn_control.log 2>&1 &
wait
echo ALL_DONE > $OUT/logs/ALL_DONE
