"""
track_lineups.py

Batched-inference rollout that logs every rotation decision agents make while
the league is in the regular-season phase.

Updated for the interpolated lineup space. There are no longer 4 named presets;
LINEUP_OPTIONS is a 1-D family produced by

    lineup_interpolator(MODEL_BEST_LINEUP, MODEL_WORST_LINEUP, w)  for w in WEIGHTS

so the action index maps monotonically onto an "effort" scalar:

    index 0            -> w = 0.0 -> MODEL_WORST_LINEUP   (minutes to worst players)
    index len//2       -> w = 0.5 -> flat rotation (equal minutes; the mean of the
                                     ascending and descending endpoints)
    index len-1        -> w = 1.0 -> MODEL_BEST_LINEUP    (minutes to best players)

Every interpolated lineup sums to 1 (a convex combination of two endpoints that
each sum to 1), so the commented-out renormalisation in constants.py is
correctly unnecessary and ratings stay comparable across options.

Alongside the raw action we log `pct_strength`: the chosen lineup's adjusted
rating as a fraction of what that roster would produce under MODEL_BEST_LINEUP,
computed with the same calc_adj_team_ratings / make_best_lineup_dict the env and
lineups.py use.

Important: we compute pct_strength BEFORE env.step(), using the lineup the action
selects, rather than reading env.league.team_adj_rating afterwards. Two reasons:
  1. team_adj_rating is only populated once run_game_simulation has run, so it is
     stale (or absent) on the first decision of a season.
  2. On the last step of a season, step() runs _setup_new_season(), which calls
     player_update / rebuild_rosters / run_rookie_draft -- so a post-step read
     would be computed against a roster that did not play those games.
"""
#%%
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

from free_agency.constants import LINEUP_OPTIONS, RS_PHASE
from free_agency.env_parallel import FreeAgencyEnv
from free_agency.lineups import decode_lineup_action, make_best_lineup_dict
from free_agency.season_runner import calc_adj_team_ratings

try:  # WEIGHTS lives in constants.py, but don't hard-fail if it isn't exported
    from free_agency.constants import WEIGHTS as LINEUP_WEIGHTS
except ImportError:
    LINEUP_WEIGHTS = np.linspace(0.0, 1.0, len(LINEUP_OPTIONS))

LINEUP_WEIGHTS = np.asarray(LINEUP_WEIGHTS, dtype=np.float64)
N_LINEUPS = len(LINEUP_OPTIONS)
assert len(LINEUP_WEIGHTS) == N_LINEUPS, "WEIGHTS and LINEUP_OPTIONS disagree in length"

# The lowest-effort option, used as the per-roster floor when normalising.
WORST_LINEUP = LINEUP_OPTIONS[int(np.argmin(LINEUP_WEIGHTS))]

#%%
CHECKPOINT_DIR = os.path.abspath("./rllib_checkpoints/saves")
RL_MODULE_DIR = os.path.join(
    CHECKPOINT_DIR, "learner_group", "learner", "rl_module", "shared_policy"
)

NUM_EPISODES = 1000
NUM_WORKERS = 4
ENVS_PER_WORKER = 16
GPUS_PER_WORKER = 0.25

OUT_DIR = "generated_data"


#%%
@ray.remote
class BatchedLineupSampler:
    """
    Runs `num_envs` copies of the environment in lockstep, batching
    forward_inference across all envs/agents, with a hook before env.step()
    that decodes and logs each team's rotation choice plus its strength
    consequences whenever the league is in the regular-season phase.
    """

    def __init__(self, rl_module_dir, num_envs, use_gpu=True):
        self.device = torch.device(
            "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        )
        self.rlm = RLModule.from_checkpoint(rl_module_dir).to(self.device)
        self.rlm.eval()
        self.action_dist_cls = self.rlm.get_inference_action_dist_cls()
        self.num_envs = num_envs
        self.envs = [FreeAgencyEnv() for _ in range(num_envs)]

        # Sanity check: the env's action space must actually expose every option.
        env0 = self.envs[0]
        if env0.n_lineup_actions != N_LINEUPS:
            raise ValueError(
                f"config.n_lineup_options is {env0.n_lineup_actions} but "
                f"LINEUP_OPTIONS has {N_LINEUPS} entries -- the tail of the "
                f"lineup space is unreachable (or the mask is the wrong width)."
            )

    def _batched_actions(self, obs_list, agent_lists):
        """
        obs_list[i]    = obs dict for env i (team -> obs dict)
        agent_lists[i] = list of active agents for env i
        Returns: list of {team: action} dicts, one per env, in the same order.
        """
        flat_index = []
        keys = None
        arrays = None

        for env_pos, (obs, agents) in enumerate(zip(obs_list, agent_lists)):
            for team in agents:
                if keys is None:
                    keys = obs[team].keys()
                    arrays = {k: [] for k in keys}
                flat_index.append((env_pos, team))
                for k in keys:
                    arrays[k].append(obs[team][k])

        batch = {
            k: torch.from_numpy(np.stack(v)).to(self.device)
            for k, v in arrays.items()
        }

        with torch.no_grad():
            output = self.rlm.forward_inference({Columns.OBS: batch})
        action_dist = self.action_dist_cls.from_logits(output[Columns.ACTION_DIST_INPUTS])
        actions = action_dist.sample().cpu()

        actions_per_env = [dict() for _ in range(len(obs_list))]
        for row, (env_pos, team) in enumerate(flat_index):
            actions_per_env[env_pos][team] = actions[row].item()
        return actions_per_env

    @staticmethod
    def _strength_metrics(env, actions):
        """
        For the lineups these actions select, return
            {team: (lineup_idx, weight, pct_strength, pct_strength_floor)}
        computed against the roster as it stands at decision time.

        pct_strength       = rating(chosen)  / rating(MODEL_BEST_LINEUP)
        pct_strength_floor = rating(worst)   / rating(MODEL_BEST_LINEUP)

        Because rating is a dot product, it is linear in the interpolation
        weight, so pct_strength is an affine function of `weight` for a fixed
        roster:  pct = floor + w * (1 - floor). The extra information in
        pct_strength is therefore entirely in the *floor* -- i.e. how much
        leverage a team's roster shape gives it over its own strength. Both are
        logged so that can be looked at directly rather than inferred.
        """
        # Start from the league's current lineups so every team has an entry
        # (calc_adj_team_ratings iterates over all config.n_teams).
        chosen = dict(env.league.team_lineups)
        idx_by_team = {}

        for team in env.agents:
            idx = int(decode_lineup_action(actions[team], env.n_contract_actions))
            idx_by_team[team] = idx
            if 0 <= idx < N_LINEUPS:
                chosen[team] = LINEUP_OPTIONS[idx]

        best_dict = make_best_lineup_dict(env.config)
        worst_dict = {team: WORST_LINEUP for team in best_dict}

        best_rating = calc_adj_team_ratings(env.league, env.config, best_dict)
        chosen_rating = calc_adj_team_ratings(env.league, env.config, chosen)
        floor_rating = calc_adj_team_ratings(env.league, env.config, worst_dict)

        out = {}
        for team, idx in idx_by_team.items():
            denom = best_rating[team]
            if denom and denom > 0:
                pct = float(chosen_rating[team] / denom)
                floor = float(floor_rating[team] / denom)
            else:  # empty roster -> undefined rather than 0
                pct, floor = np.nan, np.nan
            if (0 <= idx) & (idx < N_LINEUPS):
                weight = float(LINEUP_WEIGHTS[idx])
            else:
                weight = np.nan
            out[team] = (idx, weight, pct, floor)
        return out

    def run_episode_batch(self, episode_ids):
        n = len(episode_ids)
        envs = self.envs[:n]

        obs_list = []
        for env in envs:
            obs, info = env.reset()
            obs_list.append(obs)

        records = [[] for _ in range(n)]
        active = list(range(n))

        while active:
            agent_lists = [envs[i].agents for i in active]
            obs_subset = [obs_list[i] for i in active]
            actions_list = self._batched_actions(obs_subset, agent_lists)

            still_active = []
            for pos, i in enumerate(active):
                env = envs[i]
                actions = actions_list[pos]

                # The same integer means "contract offer" in free agency and
                # "rotation choice" in the regular season -- only decode it as
                # a lineup when it is actually being used that way.
                if (env.league.phase == RS_PHASE).all():
                    metrics = self._strength_metrics(env, actions)
                    for team in env.agents:
                        idx, weight, pct, floor = metrics[team]
                        # obs_list[i] is the observation BEFORE the action is
                        # applied, so win_pct etc. reflect what the team knew
                        # when it chose, not the result of the games this
                        # choice then triggers.
                        team_obs = obs_list[i][team]
                        records[i].append({
                            "episode": episode_ids[i],
                            "team": team,
                            "season": int(env.season),
                            # pre-increment: 0-indexed decision count in season
                            "step_in_season": int(env.playing_iter_counter),
                            "action": int(actions[team]),
                            "lineup_index": idx,
                            "effort_weight": weight,
                            "is_valid_lineup": bool(0 <= idx < N_LINEUPS),
                            "pct_strength": pct,
                            "pct_strength_floor": floor,
                            # how much control the roster shape gives the team
                            "strength_leverage": (
                                np.nan if np.isnan(floor) else 1.0 - floor
                            ),
                            "win_pct_before_pick": float(team_obs["win_pct"][0]),
                            "games_played_pct_before_pick": float(
                                team_obs["games_played_pct"][0]
                            ),
                            "standing_before_pick": float(team_obs["standing"][0]),
                            "team_rating": float(team_obs["my_team_rating"][0]),
                            "relative_team_strength": float(
                                team_obs["relative_team_strength"][0]
                            ),
                            "roster_size": int(team_obs["n_players_team"][0]),
                        })

                new_obs, rewards, terminations, truncations, infos = env.step(actions)
                obs_list[i] = new_obs

                if env.agents:
                    still_active.append(i)
            active = still_active

        return [r for env_records in records for r in env_records]


#%%
if __name__ == "__main__":
    start = time.time()
    ray.init()
    start_no_init = time.time()

    worker_cls = BatchedLineupSampler.options(num_gpus=GPUS_PER_WORKER)
    workers = [
        worker_cls.remote(
            RL_MODULE_DIR, num_envs=ENVS_PER_WORKER, use_gpu=GPUS_PER_WORKER > 0
        )
        for _ in range(NUM_WORKERS)
    ]

    episode_ids = list(range(NUM_EPISODES))
    chunks = []
    w = 0
    i = 0
    while i < len(episode_ids):
        chunks.append((w % NUM_WORKERS, episode_ids[i:i + ENVS_PER_WORKER]))
        w += 1
        i += ENVS_PER_WORKER

    print(f"{NUM_WORKERS} workers x {ENVS_PER_WORKER} envs/worker, "
          f"{len(chunks)} batches for {NUM_EPISODES} episodes, "
          f"{N_LINEUPS} lineup options")

    futures = [workers[wi].run_episode_batch.remote(chunk) for wi, chunk in chunks]
    results = ray.get(futures)
    ray.shutdown()

    df = pd.DataFrame([r for batch in results for r in batch])

    end = time.time()
    print(f"Time with ray initialisation: {end - start:.1f}s")
    print(f"Time w/o ray initialisation: {end - start_no_init:.1f}s")

    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(f"{OUT_DIR}/lineup_data.csv", index=False)
    print(df.head())

    n_bad = int((~df["is_valid_lineup"]).sum())
    if n_bad:
        print(f"\nWARNING: {n_bad} actions decoded outside [0, {N_LINEUPS}) -- "
              f"check the mask/offset, these rows were skipped by select_lineup.")

    # ---- Quick text summaries (the plots live in plot_lineups.py) ----------
    print("\nEffort weight, overall:")
    print(df["effort_weight"].describe())

    print("\nMean effort weight and pct_strength by season:")
    print(df.groupby("season")[["effort_weight", "pct_strength", "pct_strength_floor"]]
            .mean().head(20))

    print("\nMean effort weight by point in season:")
    print(df.groupby("step_in_season")[["effort_weight", "pct_strength"]].mean())

    # Is effort a response to losing? Correlate within season stage.
    n_buckets = min(3, df["step_in_season"].nunique())
    if n_buckets > 1:
        df["season_stage"] = pd.qcut(
            df["step_in_season"], q=n_buckets,
            labels=["early", "mid", "late"][:n_buckets], duplicates="drop",
        )
    else:
        df["season_stage"] = "early"

    corr = (
        df.groupby("season_stage", observed=True)
          .apply(lambda g: g["win_pct_before_pick"].corr(g["effort_weight"]))
          .rename("corr_winpct_effort")
          .reset_index()
    )
    corr.to_csv(f"{OUT_DIR}/effort_winpct_corr.csv", index=False)
    print("\nCorrelation(win_pct before pick, effort weight) by season stage:")
    print(corr)