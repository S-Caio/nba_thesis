#!/bin/bash
# All diagnostic plots of one rollout (the tables written by eval_scripts/rollout.py).
# Shared by eval_run.sh (trained policy) and sim_study/run_gather_ground_truth_data.sh (ground-truth policy).
# Usage:  bash eval_scripts/plot_all.sh <data folder> <plot folder>
set -e
DATA="$1"
OUT="$2"
PY=/d/hpc/home/cs67685/.conda/envs/rl_thesis/bin/python
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for script in plot_league plot_lineups plot_contracts plot_draft; do
    $PY -u "$HERE/$script.py" --data "$DATA" --out "$OUT"
done
