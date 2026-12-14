#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1                # rollout actors share one GPU for inference
#SBATCH --cpus-per-task=8           # one rollout worker per core (minus one for the driver). More cores = faster, if the queue allows
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval/%x_%j.log
#SBATCH --error=logs/eval/%x_%j.err

# Evaluate the current policy (rllib_checkpoints/saves): one rollout, then the league and lineup plots.
# Run from free_agency_refactor/:  sbatch eval_run.sh [N_EPISODES]   (defaults: 1000 episodes, GPU inference)
# Data -> generated_data/eval/, plots -> eval_scripts/generated_plots/<yy_mm_dd>/
set -e
mkdir -p logs/eval
PY=/d/hpc/home/cs67685/.conda/envs/rl_thesis/bin/python
N_EPISODES="${1:-1000}"
shift || true   # remaining arguments go to rollout.py

echo "Evaluation run, $N_EPISODES episodes, $(date)"
$PY -u eval_scripts/rollout.py --episodes "$N_EPISODES" --gpu "$@"
$PY -u eval_scripts/plot_league.py
$PY -u eval_scripts/plot_lineups.py
$PY -u eval_scripts/plot_contracts.py
$PY -u eval_scripts/plot_draft.py
echo "Done, $(date)"
