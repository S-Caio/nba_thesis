#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --output=nba_rotations_%j.out

python -u nba_rotations_collection.py