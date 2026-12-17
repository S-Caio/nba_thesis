#!/bin/bash
#SBATCH --partition=all
#SBATCH --cpus-per-task=16          # one rollout worker per core (minus one for the driver)
#SBATCH --mem=32G
#SBATCH --time=02:00:00            # smoke test: ~40 s per episode per worker on CPU, so ~45 min for 1000 on 15 workers
#SBATCH --output=logs/gather_data_gt/%x_%j.log
#SBATCH --error=logs/gather_data_gt/%x_%j.err

# Roll out the ground-truth policy, then the same diagnostic plots as the eval (eval_scripts/plot_all.sh).
# Run from free_agency_refactor/sim_study/:  sbatch run_gather_ground_truth_data.sh [N_EPISODES]
# With GPU inference:  sbatch --partition=gpu --gres=gpu:1 run_gather_ground_truth_data.sh 1000 --gpu
# Data -> generated_data/gt/, plots -> generated_plots/<yy_mm_dd>/
set -e
mkdir -p logs/gather_data_gt
PY=/d/hpc/home/cs67685/.conda/envs/rl_thesis/bin/python
N_EPISODES="${1:-1000}"
shift || true   # remaining arguments (e.g. --gpu) go to the gather script

echo "Ground-truth rollout, $N_EPISODES episodes, $(date)"
$PY -u gather_ground_truth_data.py --episodes "$N_EPISODES" "$@"
bash ../eval_scripts/plot_all.sh generated_data/gt "generated_plots/$(date +%y_%m_%d)"
echo "Done, $(date)"
