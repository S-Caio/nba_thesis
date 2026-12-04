#%%
import os
import numpy as np
import pandas as pd
from plotnine import *
import sys
from pathlib import Path
import joblib


project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from free_agency.env_parallel import FreeAgencyEnv
from free_agency.constants import LeagueConfig, RS_PHASE, LINEUP_OPTIONS, MODEL_BEST_LINEUP, TEAM, RATING, AGE, DRAFT_PICK_NUMBER
from free_agency.lineups import calc_pct_strength
from free_agency.parameters import ParameterHolder, draw_new_parameters
from free_agency.useful_objects.pmf_sampling import load_pmf, sample_pmf
from free_agency.utils import evolve_v5

import pickle
import json

from free_agency.useful_objects.age_distribution import AgeDistribution
from free_agency.useful_objects.rapm_model import NextSeasonRAPMModel

#%%
# from free_agency.utils import luxury_tax

# def reward_func(win_pct, made_playoffs, playoff_bonus, kappa = 0.15):
#     # position_reward = np.exp(-kappa * (position- 1))
#     win_reward = 1.0 / (1.0 + np.exp(-kappa * (win_pct - 0.5)))
#     playoff_reward = playoff_bonus if made_playoffs else 0.0
#     return win_reward + playoff_reward 

# r = reward_func(0.75, True, playoff_bonus = 1.0, kappa = 15)

# t = luxury_tax(150, 120, ParameterHolder(tax_multiplier=0.02))

# print(f"Reward of {r:.4f} and tax of {t:.4f}, for net utility of {(r - t):.4f}")
#%%
env = FreeAgencyEnv(persist_params=True)
observations, info = env.reset()

print("ENV PARAMETERS:")
print(env.parameters)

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

        # if (env.league.phase == RS_PHASE).all():
        #     # r = get_standings(env.league.team_win_pct)
        #     # print(r)
        #     print("Teams:")
        #     print(env.league.teams)
        #     print("Lineups:")
        #     print(env.league.team_lineups)
        #     print()
        #     print("Team strength ratings (adj):")
        #     print(env.league.team_adj_rating)
        #     print()
        #     print("% power used:")
        #     print(calc_pct_strength(env.league, env.config))
        if (np.array(list(env.league.team_pct_played.values())) == np.ones(30)).all():
            # print(env.league.team_adj_rating)
            print(env.team_standing)
            print(f"Rewards:")
            print(env.rewards)
            print(f"Win percentage: {env.league.team_win_pct}")
            print("COMPLETED SEASON")
            # break

#%%
team5 = np.array([2.30509798, 2.17732948, 1.97079436, 1.95482249, 2.30718844,
       3.20278709, 2.32069302, 1.40183954, 1.25328827, 5.26323462])

lineup_team5 = np.array([0.13083333, 0.13      , 0.12333333, 0.11666667, 0.10916667,
       0.09916667, 0.09166667, 0.08083333, 0.07      , 0.04833333])

team5.dot(lineup_team5) == lineup_team5.dot(team5)
print(team5.dot(lineup_team5))

best_lineup_rating = team5.dot(MODEL_BEST_LINEUP)
print(best_lineup_rating) 


# 

# calc_pct_strength(env.league, env.config)


#%%
# env.league.team_lineups
def get_data(dict):
    l = [i for i in dict.values()]
    return np.array(l)

def make_dot_product(dict1, dict2):
    l1 = get_data(dict1)
    l2 = get_data(dict2)
    return np.array([d1.dot(d2) for d1, d2 in zip(l1, l2)])

def get_diag(env):
    weighted_strength = make_dot_product(env.league.teams, env.league.team_lineups)

    min_strength = np.min(weighted_strength)
    max_strength = np.max(weighted_strength)
    std_strength = np.std(weighted_strength)
    median_strength = np.median(weighted_strength)

    return max_strength - min_strength, std_strength, median_strength 


# env.league.teams.dot(env.league.dot)
# get_data(env.league.teams)
weighted_strength = make_dot_product(env.league.teams, env.league.team_lineups)

min_strength = np.min(weighted_strength)
max_strength = np.max(weighted_strength)

print(f"Median strength = {np.median(weighted_strength)}")
print(f"Sigma = {np.std(weighted_strength)}")
print(f"Max v Min: {max_strength - min_strength}")
#%%
from free_agency.constants import LeagueConfig

env = FreeAgencyEnv()
observations, info = env.reset()

last_season = -1
TIMES = 100
records = []
records_strength = []

NOISE_LEVELS = np.arange(0.1, 1.5, 0.1)
for noise in NOISE_LEVELS:
    config = LeagueConfig(season_noise_scale = noise)
    env = FreeAgencyEnv(config = config)
    observations, info = env.reset()
    for time in range(TIMES):
        print(f"This is attempt {time} of noise level {noise}")

        while env.agents:
            # Record once at the beginning of each season
            if env.season != last_season:
                print(f"This is season {env.season}")

                last_season = env.season

            if env.num_moves == 0 and env.season != 0:
                for team in env.agents:
                    records.append({
                        "time": time,
                        "noise" : noise,
                        "team": team,
                        "season": env.season - 1,
                        "win_pct": observations[team]["win_pct"][0],
                    })

                    str_range, std_strength, median_strength = get_diag(env)

                    records_strength.append({
                        "team" : team,
                        "season" : env.season - 1,
                        "time" : time,
                        "str_range" : str_range,
                        "str_std" : std_strength,
                        "median_strength" : median_strength
                    })

            actions = {
                agent: pick_allowed_action(
                    observations[agent]["action_mask"]
                )
                for agent in env.agents
            }

            observations, rewards, terminations, truncations, infos = env.step(actions)


#%%
from plotnine import *
df = pd.DataFrame(records)

ideal_noll_scully = 0.5 / np.sqrt(82)

p = (
    ggplot(df, aes(x="noise", y="win_pct")) +
    geom_bin_2d(bins=30) +
    scale_fill_cmap(cmap_name="Greens") +
    labs(
        x="Season noise",
        y="Win %",
        fill="Frequency"
    ) 
)


p.show()

df["noise"] = pd.Categorical(df["noise"])

p_density = (
    ggplot(df, aes(x = "win_pct"))
    + geom_density()
    + facet_wrap("noise")
)

p_density.show()


summary = (
    df.groupby("noise")["win_pct"]
      .agg(
          mean="mean",
          sd="std",
          q05=lambda x: x.quantile(.05),
          q25=lambda x: x.quantile(.25),
          median="median",
          q75=lambda x: x.quantile(.75),
          q95=lambda x: x.quantile(.95),
      )
      .reset_index()
)
summary["noll_scully_ratio"] = summary["sd"] / (0.5 / np.sqrt(82))
summary

#%%
real = pd.read_csv("../../initial_code/data/processed/nba_team_win_percentages.csv")
real["win_pct"] = [float(i.split("%")[0]) / 100 for i in real["Win %"]]
real["win_pct"].agg(
    mean = "mean",
    sd = "std",
    q05 = lambda x: x.quantile(.05),
    median = "median",
    q95 = lambda x: x.quantile(.95)
)

#%%
import matplotlib.pyplot as plt
import seaborn as sns

df_strength = pd.DataFrame(records_strength)
df_strength

TO_PLOT = ["str_range", "str_std", "median_strength"]

for col in TO_PLOT:
    sns.histplot(df_strength[col])
    plt.title(col)
    plt.show()