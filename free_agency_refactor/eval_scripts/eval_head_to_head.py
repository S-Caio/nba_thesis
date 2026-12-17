"""Head-to-head: the fixed-parameter policy against the parameter-conditioned policy, in one league.

Why head-to-head: in self-play every team uses the same policy, so the league's mean reward is mostly fixed by the
structure (16 playoff bonuses per season, wins sum to a constant) and does not rank policies.

Setup: league at the default parameters (ParameterHolder(): kappa 4, playoff bonus 0.2, tax 0.4), observed, so the
parameter policy sees the values it is evaluated at; the fixed policy ignores that input. Half the teams use each
policy; the halves swap every other episode (same seed), so neither policy keeps the same teams.
Reported per policy: mean reward per team-season, win pct, payroll, share over the tax line. Unit for the
standard errors: the episode (group mean per episode), since seasons and teams within an episode are correlated.

Run from free_agency_refactor/:
  python eval_scripts/eval_head_to_head.py --fixed <ckpt dir> --param <ckpt dir> [--episodes 20]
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
from training_utils.evaluate_and_log_policy import _batch_obs_for_module


def load(ckpt):
    rlm = RLModule.from_checkpoint(os.path.abspath(os.path.join(ckpt, "learner_group/learner/rl_module/shared_policy")))
    rlm.eval()
    return rlm


@torch.no_grad()
def greedy(rlm, obs):
    agent_ids, batched = _batch_obs_for_module(obs, "cpu")
    logits = rlm.forward_inference({Columns.OBS: batched})[Columns.ACTION_DIST_INPUTS]
    return {a: int(x) for a, x in zip(agent_ids, torch.argmax(logits, dim=-1).numpy())}


def run(policies, seed, swap, n_seasons):
    """policies = {"fixed": rlm, "param": rlm}. Returns per-team arrays (reward, win, payroll, over tax) and labels."""
    np.random.seed(seed)
    config = LeagueConfig()
    config.n_seasons = n_seasons
    env = FreeAgencyEnv(config=config, persist_params=True, observe_params=True)
    obs, _ = env.reset(seed=seed)
    teams = env.possible_agents
    label = {t: ("fixed" if (i % 2 == 0) != swap else "param") for i, t in enumerate(teams)}

    reward = {t: 0.0 for t in teams}
    win, pay, over = [], [], []
    last_season = 0
    while env.agents:
        actions = {}
        for name, rlm in policies.items():
            sub = {a: o for a, o in obs.items() if label[a] == name}
            if sub:
                actions.update(greedy(rlm, sub))
        obs, rew, *_ = env.step(actions)
        for a, r in rew.items():
            reward[a] += r

        if env.num_moves == 0 and env.season > last_season:
            win.append([env.league.team_win_pct[t] for t in teams])
            p = [env.league.team_salaries[t] for t in teams]
            pay.append(p)
            over.append([x > config.luxury_tax_threshold for x in p])
            last_season = env.season

    seasons = len(win)
    out = {}
    for name in policies:
        idx = [i for i, t in enumerate(teams) if label[t] == name]
        out[name] = (np.mean([reward[teams[i]] for i in idx]) / seasons,
                     np.mean(np.array(win)[:, idx]), np.mean(np.array(pay)[:, idx]), np.mean(np.array(over)[:, idx]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", required=True)
    ap.add_argument("--param", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seasons", type=int, default=10)
    args = ap.parse_args()
    policies = {"fixed": load(args.fixed), "param": load(args.param)}

    rows = {"fixed": [], "param": []}
    for ep in range(args.episodes):
        res = run(policies, seed=ep // 2, swap=ep % 2 == 1, n_seasons=args.seasons)
        for name in rows:
            rows[name].append(res[name])
        print(f"episode {ep}: " + "  ".join(f"{n} reward/season {res[n][0]:.3f}" for n in rows), flush=True)

    print(f"\n{'policy':>7} {'reward/season':>15} {'win pct':>15} {'payroll':>15} {'over tax':>15}"
          f"   (mean ± se over {args.episodes} episodes)")
    for name, r in rows.items():
        r = np.array(r)
        m, se = r.mean(0), r.std(0, ddof=1) / np.sqrt(len(r))
        print(f"{name:>7} " + " ".join(f"{a:>8.3f}±{b:<6.3f}" for a, b in zip(m, se)))
    d = np.array(rows["param"])[:, 0] - np.array(rows["fixed"])[:, 0]
    print(f"\nparam - fixed, reward/season: {d.mean():.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f} (paired by episode)")


if __name__ == "__main__":
    main()
