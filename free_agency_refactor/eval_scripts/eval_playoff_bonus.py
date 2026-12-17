"""Does the parameter-conditioned policy react to the playoff bonus?

Runs the policy in rllib_checkpoints/saves_param (greedy) at a low and a high playoff bonus, other parameters at the
fixed defaults (ParameterHolder()), on the same seeds. Reports:
  1. flip rate: on the low-bonus runs, the share of decisions (more than one legal action) whose greedy action changes
     when only the observed bonus is set to the high value. Zero means the policy ignores the bonus.
  2. outcomes per bonus: spread of win percentages, mean payroll, share of teams over the tax line.

Run from free_agency_refactor/:  python eval_scripts/eval_playoff_bonus.py [--episodes 5] [--low 0.2] [--high 2.5]
"""
import argparse
import os
import sys

import numpy as np
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModule

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from free_agency.constants import LeagueConfig
from free_agency.env_parallel import FreeAgencyEnv
from free_agency.parameters import ParameterHolder
from training_utils.evaluate_and_log_policy import _batch_obs_for_module

BONUS_IDX = 1  # position of playoff_bonus in obs["structural_params"]


@torch.no_grad()
def greedy(rlm, batched_obs):
    logits = rlm.forward_inference({Columns.OBS: batched_obs})[Columns.ACTION_DIST_INPUTS]
    return torch.argmax(logits, dim=-1).numpy()


def run(rlm, bonus, seed, n_seasons, other_bonus=None):
    """One episode at playoff_bonus = bonus. If other_bonus is given, also counts greedy-action flips under it."""
    np.random.seed(seed)
    config = LeagueConfig()
    config.n_seasons = n_seasons
    env = FreeAgencyEnv(config=config, parameters=ParameterHolder(playoff_bonus=bonus),
                        persist_params=True, observe_params=True)
    obs, _ = env.reset(seed=seed)
    flips, decisions, seasons, last_season = 0, 0, [], 0

    while env.agents:
        agent_ids, batched = _batch_obs_for_module(obs, "cpu")
        actions = greedy(rlm, batched)

        if other_bonus is not None:
            choice = batched["action_mask"].sum(-1) > 1   # only decisions with a real choice
            swapped = dict(batched)
            swapped["structural_params"] = batched["structural_params"].clone()
            swapped["structural_params"][:, BONUS_IDX] = other_bonus
            flips += int(((greedy(rlm, swapped) != actions) & choice.numpy()).sum())
            decisions += int(choice.sum())

        obs, *_ = env.step({a: int(x) for a, x in zip(agent_ids, actions)})

        if env.num_moves == 0 and env.season > last_season:
            win = np.array([env.league.team_win_pct[t] for t in env.possible_agents])
            pay = np.array([env.league.team_salaries[t] for t in env.possible_agents])
            seasons.append((win.std(), pay.mean(), (pay > config.luxury_tax_threshold).mean()))
            last_season = env.season

    return np.array(seasons), flips, decisions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seasons", type=int, default=10)
    ap.add_argument("--low", type=float, default=0.2)
    ap.add_argument("--high", type=float, default=2.5)
    ap.add_argument("--ckpt", default="rllib_checkpoints/saves_param")
    args = ap.parse_args()

    rlm = RLModule.from_checkpoint(os.path.abspath(
        os.path.join(args.ckpt, "learner_group/learner/rl_module/shared_policy")))
    rlm.eval()

    results, flips, decisions = {}, 0, 0
    for bonus in (args.low, args.high):
        per_ep = []
        for ep in range(args.episodes):
            s, f, d = run(rlm, bonus, seed=ep, n_seasons=args.seasons,
                          other_bonus=args.high if bonus == args.low else None)
            per_ep.append(s)
            flips, decisions = flips + f, decisions + d
            print(f"bonus {bonus}: episode {ep} done", flush=True)
        results[bonus] = np.concatenate(per_ep)

    print(f"\nFlip rate (low-bonus states, bonus set to {args.high}): "
          f"{flips}/{decisions} = {flips / max(decisions, 1):.3f}")
    print(f"\n{'bonus':>6} {'sd win pct':>11} {'mean payroll':>13} {'share over tax':>15}   (mean ± se over seasons)")
    for bonus, s in results.items():
        m, se = s.mean(0), s.std(0) / np.sqrt(len(s))
        print(f"{bonus:>6} " + " ".join(f"{a:>8.3f}±{b:.3f}" for a, b in zip(m, se)))


if __name__ == "__main__":
    main()
