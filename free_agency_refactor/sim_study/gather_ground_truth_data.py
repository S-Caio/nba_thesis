"""
gather_ground_truth_data.py

Roll out the ground-truth policy (trained by train_ground_truth.py at the parameters in params_ground_truth.py)
and write the same four tables as eval_scripts/rollout.py (team_seasons, decisions, players, rapm) to
sim_study/generated_data/gt/. All the rollout logic lives in eval_scripts/rollout.py; this file only points it at
the ground-truth checkpoint and parameters.

Usage (from free_agency_refactor/sim_study/):  python gather_ground_truth_data.py [--episodes 1000] [--gpu]
"""
import argparse
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
# Ray workers do not see sys.path edits, but they inherit environment variables: lets them import eval_scripts
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(here.parent), os.environ.get("PYTHONPATH")]))

from eval_scripts.rollout import run_rollout
from free_agency.parameters import ParameterHolder
from params_ground_truth import KAPPA_WINS, PLAYOFF_BONUS, TAX_MULTIPLIER

CHECKPOINT = here / "ground_truth_checkpoints/saves/learner_group/learner/rl_module/shared_policy"
OUT_DIR = here / "generated_data/gt"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--envs-per-worker", type=int, default=4)
    ap.add_argument("--gpu", action="store_true", help="actors share one GPU for inference")
    args = ap.parse_args()

    params = ParameterHolder(kappa_wins=KAPPA_WINS, playoff_bonus=PLAYOFF_BONUS, tax_multiplier=TAX_MULTIPLIER)
    print(f"Ground-truth parameters: {params}")
    run_rollout(str(CHECKPOINT), OUT_DIR, args.episodes, args.envs_per_worker, args.gpu, parameters=params)
