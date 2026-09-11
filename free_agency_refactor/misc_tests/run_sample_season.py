#%%
import os
import numpy as np
import pandas as pd
from plotnine import *
import sys
from pathlib import Path


project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from free_agency.env_parallel import FreeAgencyEnv
from free_agency.constants import LeagueConfig


#%%
env = FreeAgencyEnv()
observations, info = env.reset()

n_free_agency = env.config.n_free_agency_actions
print(n_free_agency)

league_phase = env.league.phase
print(f"We start out in phase: {league_phase}")


def pick_allowed_action(action_mask):
    allowed_indices = np.where(action_mask == 1)[0]
    return np.random.choice(allowed_indices, 1)[0]

def are_actions_more_than_n_free_agency(actions):
    action_list = list(actions.values())
    for action in action_list:
        if action == n_free_agency:
            print("SKIP ACTION")
        elif action > n_free_agency:
            print("WOAH WOAH! Team Picked action larger than allowed")

# print(env.n_actions)
# print(env.n_contract_actions + 1)

# a = observations["team_0"]["action_mask"]
# print(len(a))
# a = a[0:n_free_agency + 1]
# len(a) 
last_season = -1
TIMES = 1

for i in range(TIMES):
    print(f"This is run {i}")
    observations, info = env.reset()
    while env.agents:
        # Record once at the beginning of each season
        if env.season != last_season:
            print(f"This is season {env.season}")

            last_season = env.season
            print(env.num_moves)

        actions = {
            agent: pick_allowed_action(
                observations[agent]["action_mask"]
            )
            for agent in env.agents
        }


        observations, rewards, terminations, truncations, infos = env.step(actions)
        # print(observations["team_0"]["win_pct"])
        # print(observations["team_0"]["win_pct_history"])

        # if (env.league.team_pct_played == np.ones(30)).all():
        #     break

#%%
from free_agency.season_runner import build_standings, draft_lottery

_, order_dict = draft_lottery()
wins = np.array([i for i in range(1, 31)])

build_standings(wins, order_dict)
