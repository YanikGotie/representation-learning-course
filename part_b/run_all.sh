#!/bin/bash
# Every Part B run, in order. Each line is train.py with that run's own config file.
# A sweep skips the runs already in results/pretrain_runs.csv, so after an interruption
# start this script again; re-running a finished pretrain or evaluate step overwrites its rows.
# The console output of every run is kept in logs/<config>.log.
set -eo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p logs
run() { echo "$(date +%H:%M) start $1"; PYTHONUNBUFFERED=1 "$PY" train.py --config "configs/$1.yaml" > "logs/$1.log" 2>&1; echo "$(date +%H:%M) done  $1"; }

# B1: tune tau (or m) per loss in the proxy setting, then train each loss in the full setting.
run sweep_temperature
echo "Copying the tuned tau / m of each loss into configs/ (commit them):"
for loss in nt_xent nt_logistic triplet; do
  cp "results/best_configs/pretrain_$loss.yaml" "configs/pretrain_$loss.yaml"
done
run sweep_batch  # batch 64 vs the batch-256 runs of sweep_temperature
for loss in nt_xent nt_logistic triplet; do
  run "pretrain_$loss"
  run "evaluate_$loss"
done

# B2: augmentation ablation with NT-Xent, then the best recipe with the best loss, full setting.
run sweep_augment
echo "Copying the best recipe into configs/ (commit it):"
cp results/best_configs/pretrain_best.yaml configs/pretrain_best.yaml
run pretrain_best
run evaluate_best

run analyze
