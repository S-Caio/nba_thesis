"""
track_lineups.py

Same batched-inference rollout pattern as gather_data.py, but instead of
(or in addition to) recording win_pct at season boundaries, it records
every lineup/rotation decision a team makes while the league is in the
regular-season phase: which of the 4 preset rotations was picked, by
which team, in which season, and at which point within that season.

Key idea: the raw integer action means different things in different
phases (contract offer during free agency, rotation choice during the
regular season). We only decode+log an action as a "lineup pick" when
`env.league.phase == RS_PHASE`, and we decode it with the exact same
`decode_lineup_action` call the environment itself uses in
`regular_season_flow`, so there's no guessing at the action-to-rotation
mapping.
"""
#%%
import numpy as np
import pandas as pd
import os
import torch
import ray
import time
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.core.columns import Columns
import sys

from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from free_agency.env_parallel import FreeAgencyEnv
from free_agency.lineups import decode_lineup_action
from free_agency.constants import RS_PHASE

# Order must match LINEUP_OPTIONS in constants.py:
# LINEUP_A -> BALANCED_WIN, LINEUP_B -> BALANCED_TANK,
# LINEUP_C -> CONCENTRATED_WIN, LINEUP_D -> CONCENTRATED_TANK
LINEUP_NAMES = [
    "BALANCED_WIN",
    "BALANCED_TANK",
    "CONCENTRATED_WIN",
    "CONCENTRATED_TANK",
]

#%%
CHECKPOINT_DIR = os.path.abspath("./rllib_checkpoints/saves")
RL_MODULE_DIR = os.path.join(CHECKPOINT_DIR, "learner_group", "learner", "rl_module", "shared_policy")

NUM_EPISODES = 1000
NUM_WORKERS = 4
ENVS_PER_WORKER = 16
GPUS_PER_WORKER = 0.25


#%%
@ray.remote
class BatchedLineupSampler:
    """
    Runs `num_envs` copies of the environment in lockstep, batching the
    forward_inference call across all envs/agents, exactly like
    BatchedEpisodeSampler in gather_data.py. The only addition is a hook
    right before env.step() that logs each team's decoded lineup choice
    whenever the league is in the regular-season phase.
    """

    def __init__(self, rl_module_dir, num_envs, use_gpu=True):
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        self.rlm = RLModule.from_checkpoint(rl_module_dir).to(self.device)
        self.rlm.eval()
        self.action_dist_cls = self.rlm.get_inference_action_dist_cls()
        self.num_envs = num_envs
        self.envs = [FreeAgencyEnv() for _ in range(num_envs)]

    def _batched_actions(self, obs_list, agent_lists):
        """
        obs_list[i]    = obs dict for env i (team -> obs dict)
        agent_lists[i] = list of active agents for env i
        Returns: list of {team: action} dicts, one per env, in the same order.
        """
        flat_index = []  # (env position, team) for every row in the batch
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

    def run_episode_batch(self, episode_ids):
        """
        Runs len(episode_ids) episodes, one per env slot, to completion,
        returning one record per (team, regular-season-step) with the
        rotation that team picked.
        """
        n = len(episode_ids)
        envs = self.envs[:n]

        obs_list = []
        for env in envs:
            obs, info = env.reset()
            obs_list.append(obs)

        lineup_records = [[] for _ in range(n)]
        active = list(range(n))  # positions still running

        while active:
            agent_lists = [envs[i].agents for i in active]
            obs_subset = [obs_list[i] for i in active]
            actions_list = self._batched_actions(obs_subset, agent_lists)

            still_active = []
            for pos, i in enumerate(active):
                env = envs[i]
                actions = actions_list[pos]

                # The same integer means "contract offer" during free agency
                # and "rotation choice" during the regular season -- only log
                # it as a lineup pick when it's actually being used that way.
                in_rs_phase = (env.league.phase == RS_PHASE).all()
                if in_rs_phase:
                    for team in env.agents:
                        action = actions[team]
                        lineup_idx = int(decode_lineup_action(action, env.n_contract_actions))
                        # obs_list[i] is the observation BEFORE this action is
                        # applied, so win_pct/games_played_pct here reflect
                        # what the team knew when it made the choice -- e.g.
                        # "we're 2-8 so far this season" -- rather than the
                        # result of the games this action then triggers.
                        team_obs = obs_list[i][team]
                        lineup_records[i].append({
                            "episode": episode_ids[i],
                            "team": team,
                            "season": int(env.season),
                            # step_in_season is logged pre-increment, so it's
                            # the 0-indexed decision count within this season.
                            "step_in_season": int(env.playing_iter_counter),
                            "action": int(action),
                            "lineup_index": lineup_idx,
                            "lineup_name": LINEUP_NAMES[lineup_idx],
                            "win_pct_before_pick": float(team_obs["win_pct"][0]),
                            "games_played_pct_before_pick": float(team_obs["games_played_pct"][0]),
                        })

                new_obs, rewards, terminations, truncations, infos = env.step(actions)
                obs_list[i] = new_obs

                if env.agents:
                    still_active.append(i)
            active = still_active

        return [r for env_records in lineup_records for r in env_records]


#%%
if __name__ == "__main__":
    start = time.time()
    ray.init()
    start_no_init = time.time()

    worker_cls = BatchedLineupSampler.options(num_gpus=GPUS_PER_WORKER)
    workers = [
        worker_cls.remote(RL_MODULE_DIR, num_envs=ENVS_PER_WORKER, use_gpu=GPUS_PER_WORKER > 0)
        for _ in range(NUM_WORKERS)
    ]

    # Hand out episodes to workers in chunks of ENVS_PER_WORKER, round-robin.
    episode_ids = list(range(NUM_EPISODES))
    chunks = []
    w = 0
    i = 0
    while i < len(episode_ids):
        chunk = episode_ids[i:i + ENVS_PER_WORKER]
        chunks.append((w % NUM_WORKERS, chunk))
        w += 1
        i += ENVS_PER_WORKER

    print(f"{NUM_WORKERS} workers x {ENVS_PER_WORKER} envs/worker, "
          f"{len(chunks)} batches for {NUM_EPISODES} episodes")

    futures = [workers[wi].run_episode_batch.remote(chunk) for wi, chunk in chunks]
    results = ray.get(futures)  # list of lists of records

    all_records = [record for batch_records in results for record in batch_records]
    df = pd.DataFrame(all_records)

    end = time.time()
    print(f"Time with ray initialisation: {end - start}")
    print(f"Time w/o ray initialisation {end - start_no_init}")

    print(df.head())

    os.makedirs("generated_data", exist_ok=True)
    df.to_csv("generated_data/lineup_data.csv", index=False)

    # --- Which rotation gets picked, overall --------------------------
    overall_counts = (
        df["lineup_name"]
        .value_counts(normalize=True)
        .rename("share")
        .reset_index()
        .rename(columns={"index": "lineup_name"})
    )
    print("\nOverall pick rate across all teams/seasons:")
    print(overall_counts)

    # --- When: pick rate by season (does behavior drift over the run?) --
    by_season = (
        df.groupby(["season", "lineup_name"]).size().rename("count").reset_index()
    )
    by_season["share"] = (
        by_season["count"] / by_season.groupby("season")["count"].transform("sum")
    )
    by_season.to_csv("generated_data/lineup_by_season.csv", index=False)
    print("\nPick rate by season (head):")
    print(by_season.head(20))

    # --- Which teams favor which rotations ------------------------------
    by_team = (
        df.groupby(["team", "lineup_name"]).size().rename("count").reset_index()
    )
    by_team["share"] = (
        by_team["count"] / by_team.groupby("team")["count"].transform("sum")
    )
    by_team.to_csv("generated_data/lineup_by_team.csv", index=False)
    print("\nPick rate by team (head):")
    print(by_team.head(20))

    # --- When within a season a rotation tends to get picked -------------
    by_step = (
        df.groupby(["step_in_season", "lineup_name"]).size().rename("count").reset_index()
    )
    by_step["share"] = (
        by_step["count"] / by_step.groupby("step_in_season")["count"].transform("sum")
    )
    by_step.to_csv("generated_data/lineup_by_step.csv", index=False)

    # --- Does losing early in the season predict picking a "tank" lineup? ---
    df["is_tank"] = df["lineup_name"].str.endswith("_TANK")

    # Bucket how early/late in the season the pick was made, then compare
    # the average pre-pick win_pct for tank vs. non-tank choices in each
    # bucket. If tanking is a reaction to losing, tank picks should show a
    # noticeably lower average win_pct_before_pick than non-tank picks,
    # especially in the "early" bucket.
    max_step = df["step_in_season"].max()
    n_buckets = min(3, max_step + 1) if pd.notna(max_step) else 1
    if n_buckets > 1:
        df["season_stage"] = pd.qcut(
            df["step_in_season"], q=n_buckets, labels=["early", "mid", "late"][:n_buckets], duplicates="drop"
        )
    else:
        df["season_stage"] = "early"

    tank_vs_win_pct = (
        df.groupby(["season_stage", "is_tank"])["win_pct_before_pick"]
        .agg(["mean", "count"])
        .reset_index()
    )
    tank_vs_win_pct.to_csv("generated_data/tank_vs_win_pct.csv", index=False)
    print("\nAvg win_pct at the moment a lineup is picked, tank vs. non-tank, by season stage:")
    print(tank_vs_win_pct)

    # Same thing but per-team, so you can see if specific GMs tank in
    # response to losing while others don't.
    tank_vs_win_pct_by_team = (
        df.groupby(["team", "is_tank"])["win_pct_before_pick"]
        .agg(["mean", "count"])
        .reset_index()
    )
    tank_vs_win_pct_by_team.to_csv("generated_data/tank_vs_win_pct_by_team.csv", index=False)

    ray.shutdown()

    from plotnine import (
    ggplot, aes, geom_line, geom_bar, geom_boxplot, geom_smooth, geom_point,
    facet_wrap, labs, theme_minimal, theme, element_text, scale_fill_brewer,
    position_dodge, geom_col
    )
    import pandas as pd
    import datetime

    today = datetime.datetime.today().strftime("%d_%m_%y")

    DESTINATION = "eval_scripts/generated_plots/"

    df = pd.read_csv("generated_data/lineup_data.csv")
    df["is_tank"] = df["lineup_name"].str.endswith("_TANK")

    # ---------------------------------------------------------------------
    # 1. How lineup choice shifts across seasons (does the policy drift?)
    # ---------------------------------------------------------------------
    by_season = (
        df.groupby(["season", "lineup_name"]).size().rename("count").reset_index()
    )
    by_season["share"] = by_season["count"] / by_season.groupby("season")["count"].transform("sum")

    p1 = (
        ggplot(by_season, aes(x="season", y="share", color="lineup_name"))
        + geom_line(size=1.2)
        + geom_point(size=2)
        + labs(title="Lineup pick share by season", x="Season", y="Share of picks", color="Rotation")
        + theme_minimal()
    )
    p1.save(f"{DESTINATION}plot_pick_share_by_season_{today}.pdf", dpi=150, width=8, height=5)

    # ---------------------------------------------------------------------
    # 2. How lineup choice shifts across a single season (early vs late picks)
    # ---------------------------------------------------------------------
    by_step = (
        df.groupby(["step_in_season", "lineup_name"]).size().rename("count").reset_index()
    )
    by_step["share"] = by_step["count"] / by_step.groupby("step_in_season")["count"].transform("sum")

    p2 = (
        ggplot(by_step, aes(x="step_in_season", y="share", fill="lineup_name"))
        + geom_col(position="stack")
        + labs(title="Lineup pick share by point in season", x="Step within season", y="Share of picks", fill="Rotation")
        + theme_minimal()
    )
    p2.save(f"{DESTINATION}plot_pick_share_by_step_{today}.pdf", dpi=150, width=8, height=5)

    # ---------------------------------------------------------------------
    # 3. Per-team tendencies (which GMs favor which rotation)
    # ---------------------------------------------------------------------
    by_team = (
        df.groupby(["team", "lineup_name"]).size().rename("count").reset_index()
    )
    by_team["share"] = by_team["count"] / by_team.groupby("team")["count"].transform("sum")

    p3 = (
        ggplot(by_team, aes(x="team", y="share", fill="lineup_name"))
        + geom_col(position="stack")
        + labs(title="Lineup pick share by team", x="Team", y="Share of picks", fill="Rotation")
        + theme_minimal()
        + theme(axis_text_x=element_text(rotation=90, size=6))
    )
    p3.save(f"{DESTINATION}plot_pick_share_by_team_{today}.pdf", dpi=150, width=10, height=6)

    # ---------------------------------------------------------------------
    # 4. The tanking question: win_pct at the moment of the pick, tank vs. not
    # ---------------------------------------------------------------------
    p4 = (
        ggplot(df, aes(x="lineup_name", y="win_pct_before_pick", fill="is_tank"))
        + geom_boxplot()
        + labs(
            title="Win % at moment of pick, by rotation chosen",
            x="Rotation", y="Win % before pick", fill="Is tank lineup"
        )
        + theme_minimal()
        + theme(axis_text_x=element_text(rotation=30, ha="right"))
    )
    p4.save(f"{DESTINATION}plot_winpct_by_lineup_{today}.pdf", dpi=150, width=8, height=5)

    # ---------------------------------------------------------------------
    # 5. Same thing, but split by how early/late in the season the pick was
    #    (this is the clearest test of "do teams tank when they're already
    #    losing early", vs. giving up only once it's too late anyway)
    # ---------------------------------------------------------------------
    n_buckets = min(3, df["step_in_season"].nunique())
    df["season_stage"] = pd.qcut(
        df["step_in_season"], q=n_buckets, labels=["early", "mid", "late"][:n_buckets], duplicates="drop"
    )

    p5 = (
        ggplot(df, aes(x="is_tank", y="win_pct_before_pick", fill="is_tank"))
        + geom_boxplot()
        + facet_wrap("~season_stage")
        + labs(
            title="Win % before pick: tank vs. non-tank, by season stage",
            x="Chose a tank lineup?", y="Win % before pick"
        )
        + theme_minimal()
    )
    p5.save(f"{DESTINATION}plot_tank_vs_winpct_by_stage_{today}.pdf", dpi=150, width=9, height=5)

    # ---------------------------------------------------------------------
    # 6. Trend line: win_pct vs. likelihood of tanking, smoothed
    # ---------------------------------------------------------------------
    p6 = (
        ggplot(df, aes(x="win_pct_before_pick", y="is_tank"))
        + geom_point(alpha=0.05)
        + geom_smooth(method="loess", color="red")
        + labs(
            title="Probability of picking a tank lineup vs. current win %",
            x="Win % before pick", y="Chose tank lineup (0/1)"
        )
        + theme_minimal()
    )
    p6.save(f"{DESTINATION}plot_tank_probability_vs_winpct_{today}.pdf", dpi=150, width=8, height=5)