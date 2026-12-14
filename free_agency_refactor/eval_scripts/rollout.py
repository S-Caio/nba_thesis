"""
rollout.py

One Monte Carlo pass of the trained policy through the league. Everything the eval plots need is recorded in a
single rollout and written to four flat tables in OUT_DIR:

  team_seasons.parquet  one row per (episode, season, team): season outcome, strength, payroll
  decisions.parquet     one row per (episode, season, regular-season pick, team): lineup choice, the state at
                        the pick, and expected vs realised wins over the games that pick governs
  players.parquet       one row per (episode, season, player in the pool): true talent, belief, age, team
  rapm.parquet          one row per (episode, season, player who played): the season's simulated RAPM, read at
                        the season's end, before retirements (diagnostics only; agents never see it)

Snapshots (players, payroll, strength) are taken at the first regular-season pick of each season: free agency
and the draft are over, and rosters stay fixed until the season ends.

Speed: one Ray actor per allocated core (minus the driver); within an actor several envs run in lockstep so the
policy does one forward pass per step for all of them. On CPU the forward pass is ~80% of the time (profiled:
~50 ms per 120-agent batch on one core, env stepping ~20%), so --gpu lets all actors share one GPU for inference.

Usage:  python eval_scripts/rollout.py [--episodes 1000] [--envs-per-worker 4] [--gpu]   (run from free_agency_refactor/)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import ray
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModule

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from free_agency.constants import (AGE, BELIEF, CONTRACT_LEN, DRAFT_PICK_NUMBER, SALARY, LINEUP_OPTIONS, MODEL_BEST_LINEUP, RATING, RS_PHASE, TEAM,
                                   WEIGHTS, PLAYER_UID, RFA_ELIGIBLE)
from free_agency.env_parallel import FreeAgencyEnv
from free_agency.lineups import decode_lineup_action
from free_agency.season_runner import PLAYOFF_CUTOFF, effective_lineup
from free_agency.utils import luxury_tax

RL_MODULE_DIR = str(project_root / "rllib_checkpoints/saves/learner_group/learner/rl_module/shared_policy")
OUT_DIR = project_root / "generated_data/eval"
PCT_PER_STEP = 0.2   # must match pct_to_play in FreeAgencyEnv.regular_season_flow


def lineup_ratings(talent_by_team, filled_by_team, lineup_by_team, teams):
    """Minutes-weighted team rating, exactly as season_runner.calc_adj_team_ratings computes it."""
    return np.array([talent_by_team[t] @ effective_lineup(lineup_by_team[t], filled_by_team[t]) for t in teams])


def expected_wins(ratings, games, n_teams):
    """Sum of logistic win probabilities over a list of (a, b) games, per team (season_sim.play_season's model)."""
    if len(games) == 0:
        return np.zeros(n_teams)
    a, b = games[:, 0], games[:, 1]
    p = 1.0 / (1.0 + np.exp(-(ratings[a] - ratings[b])))
    out = np.zeros(n_teams)
    np.add.at(out, a, p)
    np.add.at(out, b, 1.0 - p)
    return out


@ray.remote(num_cpus=1)
class Sampler:
    def __init__(self, rl_module_dir, num_envs, use_gpu=False, parameters=None):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if use_gpu else "cpu")
        self.rlm = RLModule.from_checkpoint(rl_module_dir).to(self.device)
        self.rlm.eval()
        self.dist_cls = self.rlm.get_inference_action_dist_cls()
        # parameters only change the reward (and its tax term), which the policy does not observe
        self.envs = [FreeAgencyEnv(parameters=parameters) for _ in range(num_envs)]

    def _batched_actions(self, obs_list, agent_lists):
        """One forward pass for every active agent in every env."""
        index, arrays = [], None
        for env_pos, (obs, agents) in enumerate(zip(obs_list, agent_lists)):
            for team in agents:
                if arrays is None:
                    arrays = {k: [] for k in obs[team]}
                index.append((env_pos, team))
                for k, v in obs[team].items():
                    arrays[k].append(v)
        batch = {k: torch.from_numpy(np.stack(v)).to(self.device) for k, v in arrays.items()}
        with torch.no_grad():
            out = self.rlm.forward_inference({Columns.OBS: batch})
        actions = self.dist_cls.from_logits(out[Columns.ACTION_DIST_INPUTS]).sample().cpu().numpy()
        per_env = [dict() for _ in obs_list]
        for row, (env_pos, team) in enumerate(index):
            per_env[env_pos][team] = int(actions[row])
        return per_env

    @staticmethod
    def _season_snapshot(env, episode):
        """Players and team-level state at the first pick of a regular season."""
        lg, teams = env.league, env.possible_agents
        p = lg.players
        players = pd.DataFrame({
            "episode": episode, "season": env.season, "player": np.arange(len(p)),
            "rating": p[:, RATING], "belief": p[:, BELIEF], "age": p[:, AGE],
            "team": p[:, TEAM].astype(int) - 1,   # -1 = free agent (TEAM is 1-indexed, 0 = unsigned)
            "contract_len": p[:, CONTRACT_LEN], "salary": p[:, SALARY],   # seasons left incl. this one; $M
            "draft_pick": p[:, DRAFT_PICK_NUMBER],
            # Persistent id (rows are reused for new people; the id is not) and restricted-free-agent flag
            "uid": p[:, PLAYER_UID].astype(np.int64), "rfa": p[:, RFA_ELIGIBLE].astype(np.int8),
        })
        filled = {t: lg.team_player_ids[t] >= 0 for t in teams}
        best = {t: MODEL_BEST_LINEUP for t in teams}
        payroll = np.array([lg.team_salaries[t] for t in teams])
        team_rows = {
            t: {
                "episode": episode, "season": env.season, "team": t,
                "true_strength": s_true, "belief_strength": s_bel,
                "payroll": pay, "tax_penalty": float(luxury_tax(pay, env.config.luxury_tax_threshold,
                                                                env.parameters)),
                "roster_size": int(filled[t].sum()),
                "exp_wins_true": 0.0, "exp_wins_belief": 0.0,
            }
            for t, s_true, s_bel, pay in zip(
                teams,
                lineup_ratings(lg.teams, filled, best, teams),
                lineup_ratings(lg.teams_belief, filled, best, teams),
                payroll)
        }
        return players, team_rows

    def run(self, episode_ids):
        n = len(episode_ids)
        envs = self.envs[:n]
        obs_list = [env.reset()[0] for env in envs]
        teams = envs[0].possible_agents
        n_teams = len(teams)

        team_seasons, decisions, players, rapm = [], [], [], []
        current = [None] * n        # team rows of the season being played, per env
        active = list(range(n))

        while active:
            actions_list = self._batched_actions([obs_list[i] for i in active], [envs[i].agents for i in active])
            still_active = []
            for pos, i in enumerate(active):
                env, actions, ep = envs[i], actions_list[pos], episode_ids[i]
                lg = env.league
                in_season = (lg.phase == RS_PHASE).all()

                if in_season:
                    if env.playing_iter_counter == 0:
                        snap_players, current[i] = self._season_snapshot(env, ep)
                        players.append(snap_players)

                    idx = {t: int(decode_lineup_action(actions[t], env.n_contract_actions)) for t in teams}
                    chosen = {t: LINEUP_OPTIONS[idx[t]] if 0 <= idx[t] < len(LINEUP_OPTIONS) else lg.team_lineups[t]
                              for t in teams}
                    best = {t: MODEL_BEST_LINEUP for t in teams}
                    filled = {t: lg.team_player_ids[t] >= 0 for t in teams}
                    r_true = lineup_ratings(lg.teams, filled, chosen, teams)
                    r_best = lineup_ratings(lg.teams, filled, best, teams)
                    r_bel = lineup_ratings(lg.teams_belief, filled, chosen, teams)

                    # COUPLING: repeats season_sim.play_season's rule for which games this step plays
                    # (start at the number of games already played, take round(len(g_list) * pct) games).
                    start = int(np.sum(env.wins))
                    games = np.array(env.g_list[start:start + round(len(env.g_list) * PCT_PER_STEP)])
                    ew_true = expected_wins(r_true, games, n_teams)
                    ew_bel = expected_wins(r_bel, games, n_teams)
                    games_in_chunk = np.bincount(games.ravel(), minlength=n_teams) if len(games) else np.zeros(n_teams)
                    wins_before = env.wins.copy()
                    step_in_season = env.playing_iter_counter

                    pre = obs_list[i]
                    for k, t in enumerate(teams):
                        w = WEIGHTS[idx[t]] if 0 <= idx[t] < len(WEIGHTS) else np.nan
                        decisions.append({
                            "episode": ep, "season": env.season, "step_in_season": step_in_season, "team": t,
                            "lineup_index": idx[t], "effort_weight": w,
                            "win_pct_before": float(pre[t]["win_pct"][0]),
                            "games_played_pct_before": float(pre[t]["games_played_pct"][0]),
                            "standing_before": float(pre[t]["standing"][0]),
                            "relative_team_strength": float(pre[t]["relative_team_strength"][0]),
                            "strength_given_up": r_best[k] - r_true[k],
                            "exp_wins_true": ew_true[k], "exp_wins_belief": ew_bel[k],
                            "games": int(games_in_chunk[k]),
                        })
                        current[i][t]["exp_wins_true"] += ew_true[k]
                        current[i][t]["exp_wins_belief"] += ew_bel[k]
                    n_dec = len(teams)

                season_before = env.season
                obs_list[i], rewards, _, _, _ = env.step(actions)

                if in_season:
                    season_ended = env.season != season_before
                    # At a season's end, _setup_new_season zeroes env.wins; team_win_pct still holds the final record.
                    wins_after = (np.array([round(lg.team_win_pct[t] * 82) for t in teams]) if season_ended
                                  else env.wins)
                    chunk_wins = np.asarray(wins_after) - wins_before
                    for k, row in enumerate(decisions[-n_dec:]):
                        row["wins"] = float(chunk_wins[k])

                    if season_ended:
                        for k, t in enumerate(teams):
                            row = current[i][t]
                            row["wins"] = float(wins_after[k])
                            row["win_pct"] = wins_after[k] / 82
                            row["rank"] = int(env.team_standing[t])
                            row["made_playoffs"] = row["rank"] <= PLAYOFF_CUTOFF
                            row["reward"] = float(rewards[t])
                            team_seasons.append(row)
                        r = lg.season_rapm   # set by observe_season inside this step, before retirements
                        rapm.append(pd.DataFrame({"episode": ep, "season": season_before,
                                                  "rapm": r[~np.isnan(r)]}))

                if env.agents:
                    still_active.append(i)
            active = still_active

        return team_seasons, decisions, pd.concat(players, ignore_index=True), pd.concat(rapm, ignore_index=True)


def run_rollout(checkpoint, out, episodes, envs_per_worker, gpu, parameters=None):
    """Roll out the policy at `checkpoint` for `episodes` episodes and write the four tables to `out`.
    parameters: a ParameterHolder for the env (None = the env's defaults)."""
    t0 = time.time()
    n_cpus = len(os.sched_getaffinity(0))
    ray.init(num_cpus=n_cpus, num_gpus=1 if gpu else 0, include_dashboard=False)
    n_workers = max(1, n_cpus - 1)   # one core left for the driver
    actor = Sampler.options(num_gpus=1 / n_workers) if gpu else Sampler
    workers = [actor.remote(checkpoint, envs_per_worker, gpu, parameters) for _ in range(n_workers)]

    chunks = [list(range(s, min(s + envs_per_worker, episodes)))
              for s in range(0, episodes, envs_per_worker)]
    print(f"{'GPU' if gpu else 'CPU'} inference, {n_workers} workers x {envs_per_worker} envs, {len(chunks)} chunks, {episodes} episodes",
          flush=True)
    results = ray.get([workers[k % n_workers].run.remote(c) for k, c in enumerate(chunks)])
    ray.shutdown()
    print(f"Rollout done in {time.time() - t0:.0f}s", flush=True)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    team_seasons = pd.DataFrame([r for ts, _, _, _ in results for r in ts])
    decisions = pd.DataFrame([r for _, d, _, _ in results for r in d])
    players = pd.concat([p for _, _, p, _ in results], ignore_index=True)
    rapm = pd.concat([r for _, _, _, r in results], ignore_index=True)
    team_seasons.to_parquet(out / "team_seasons.parquet", index=False)
    decisions.to_parquet(out / "decisions.parquet", index=False)
    players.to_parquet(out / "players.parquet", index=False)
    rapm.to_parquet(out / "rapm.parquet", index=False)
    print(f"Wrote {len(team_seasons)} team-seasons, {len(decisions)} decisions, {len(players)} player rows to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--envs-per-worker", type=int, default=4)
    ap.add_argument("--checkpoint", default=RL_MODULE_DIR)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--gpu", action="store_true", help="actors share one GPU for inference")
    args = ap.parse_args()
    run_rollout(args.checkpoint, args.out, args.episodes, args.envs_per_worker, args.gpu)


if __name__ == "__main__":
    main()
