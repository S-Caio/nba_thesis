#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --mem=32GB
#SBATCH --output=logs/gather_data_gt/%x_%j.log       # %x = Job Name, %j = Job ID
#SBATCH --error=logs/gather_data_gt/%x_%j.err        # %x = Job Name, %j = Job ID
#SBATCH --gres=gpu:1 
#SBATCH --cpus-per-task=16

LOG_DIR="./logs/gather_data_gt"
# ---------------------

echo " Running data gathering"
echo " Time:            $(date)"

# Create logs directory if it doesn't exist
mkdir -p "$LOG_DIR"

python -u "gather_ground_truth_data.py"
echo "Finished gather_data_ground_truth.py"