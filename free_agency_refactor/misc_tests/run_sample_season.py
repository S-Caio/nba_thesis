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
from free_agency.constants import LeagueConfig, RS_PHASE, LINEUP_OPTIONS, MODEL_BEST_LINEUP, TEAM
from free_agency.lineups import calc_pct_strength
from free_agency.parameters import ParameterHolder, draw_new_parameters
from free_agency.useful_objects.pmf_sampling import load_pmf, sample_pmf

import pickle
import json

sys.path.insert(1, "../../initial_code/")
from samplers.age_distribution import AgeDistribution 
#%%
DRAFT_NUMBER_PATH = "../../initial_code/samplers/draft_number_dist.json"
ORIGINAL_CONTRACT_LENGTH_PATH = "../../initial_code/samplers/year_of_contract_collapse_dist.json"

pmf = load_pmf(DRAFT_NUMBER_PATH)
dn = sample_pmf(pmf, 1000, rng = np.random.default_rng())
qplot(dn, geom = "bar")

orig_contract_obj = load_pmf(ORIGINAL_CONTRACT_LENGTH_PATH)

#%%
SAMPLER_DIR = "../../initial_code/samplers"
RF_PATH = f"{SAMPLER_DIR}/rf_contract_yrs_remaining"
PREP_PATH = f"{SAMPLER_DIR}/preprocessing_collapse_years.json"

# Load once, not on every call
_RF = joblib.load(RF_PATH)
with open(RF_PATH + "_meta.json") as f:
    _META = json.load(f)
with open(PREP_PATH) as f:
    _PREP = json.load(f)
# Maps the forest's class codes to actual years remaining (1..5)
_LEVELS = np.asarray(_META["levels"])[np.asarray(_RF.classes_, dtype=int)]

SIM_COLS = ["rating", "age", "draft_number", "is_rookie", "year_of_contract_collapse"]

def build_raw_matrix(temp, prep, season=2027, missing_lag_vet=None):
    """
    temp : (n, 5) array, columns = [RATING, AGE, DRAFT_PICK_NUMBER, IS_ROOKIE, year_of_contract]
    Returns an (n, 7) array in the order of prep["raw_cols"].
    """
    temp = np.asarray(temp, dtype=float)
    if temp.shape[1] != len(SIM_COLS):
        raise ValueError(f"Expected {len(SIM_COLS)} columns {SIM_COLS}, got {temp.shape[1]}")
    n = len(temp)
    rating, age, draft, is_rookie, yoc = temp.T

    # Undrafted -> 61, as in training (adjust to your sim's encoding)
    draft = np.where(np.isnan(draft) | (draft <= 0) | (draft > 60), 61, draft)

    cols = {
        # Rookies have no NBA history, so rapm_lag was 0 in training
        "rapm_lag": np.where(is_rookie == 1, 0.0, rating),
        "age": age,
        "is_rookie": is_rookie,
        "missing_lag_vet": np.zeros(n) if missing_lag_vet is None else missing_lag_vet,
        "season": np.full(n, season),     # unused by your edited prepare_features (new_CBA = 1), but still a raw column
        "year_of_contract_collapse": np.clip(yoc, 1, 5),
        "draft_number": draft,
    }
    # Selected by name, so it always follows the saved raw_cols order
    return np.column_stack([cols[c] for c in prep["raw_cols"]])

def prepare_features(X_raw, prep, scale=False):
    """Same as the training script: raw columns -> model design matrix."""
    X = np.asarray(X_raw, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    raw_cols = prep["raw_cols"]
    if X.shape[1] != len(raw_cols):
        raise ValueError(f"Expected {len(raw_cols)} columns {raw_cols}, got {X.shape[1]}")
    if np.isnan(X).any():
        raise ValueError("X_raw contains NaN values")
    c = {name: X[:, i] for i, name in enumerate(raw_cols)}

    undrafted = (c["draft_number"] == prep["undrafted_draft_number"]).astype(float)
    feats = {
        "rapm_lag": c["rapm_lag"],
        "age": c["age"],
        "age_squared": c["age"] ** 2,
        "is_rookie": c["is_rookie"],
        "missing_lag_vet": c["missing_lag_vet"],
        "new_CBA": (c["season"] >= prep["new_cba_season"]).astype(float),
        "year_of_contract_collapse": c["year_of_contract_collapse"],
        "draft_number": c["draft_number"],
        "draft_number_squared": c["draft_number"] ** 2,
        "undrafted": undrafted,
        "is_rookie_undrafted": c["is_rookie"] * undrafted,
    }
    if "collapse_years" in c:
        feats["collapse_years"] = c["collapse_years"]
    out = np.column_stack([feats[n] for n in prep["design_cols"]])
    if scale:
        for name in prep["continuous_cols"]:
            j = prep["design_cols"].index(name)
            out[:, j] = (out[:, j] - prep["mean"][name]) / prep["std"][name]
    return out

def sample_contract_years(temp, prep=_PREP, rf=_RF, levels=_LEVELS, rng=None,
                          return_probs=False):
    rng = np.random.default_rng() if rng is None else rng
    X = prepare_features(build_raw_matrix(temp, prep), prep, scale=False)  # RF was trained unscaled
    probs = rf.predict_proba(X)                                            # (n, n_classes)

    # Vectorised categorical draw, one per row
    cum = probs.cumsum(axis=1)
    idx = (rng.random((len(probs), 1)) > cum).sum(axis=1).clip(max=len(levels) - 1)
    years = levels[idx]
    return (years, probs) if return_probs else years
#%%
from free_agency.state import _generate_players
from free_agency.state import new_league_state, pick_initial_players

config = LeagueConfig()
state = new_league_state(config, possible_agents=[f"team_{i}" for i in range(31)])
print(state.players)

#%%
from free_agency.state import initial_endowment

initial_endowment(state, config)

#%%
from free_agency.constants import RATING, AGE, DRAFT_PICK_NUMBER, IS_ROOKIE
players[0:100, :4]
# Simulating initial_endowment
players_to_assign, n_per_team = pick_initial_players(config)
picked_players = state.players[players_to_assign]
n_picked_players = len(picked_players)


# How many players go to each team
while True:
    repeated = np.repeat(np.arange(1, config.n_teams + 1), n_per_team)
    counts = np.random.multinomial(n_picked_players, 
                            np.ones(config.n_teams) / config.n_teams)

    # print(counts)
    if np.all(counts <= config.players_per_team): 
        break
team_ids = np.repeat(np.arange(1, config.n_teams + 1), counts)
np.random.shuffle(team_ids)

# Assigning players to teams
state.players[players_to_assign, TEAM] = team_ids

original_contract_length = sample_pmf(orig_contract_obj, n_picked_players)
print(original_contract_length.shape)
temp_player_array = state.players[players_to_assign, :][:, [RATING, AGE, DRAFT_PICK_NUMBER, IS_ROOKIE]]
print(temp_player_array.shape)
# temp_player_array[:, temp_player_array.shape[2] + 1] = original_contract_length
temp_player_array = np.hstack([temp_player_array, original_contract_length[:, np.newaxis]])
print(temp_player_array.shape)

c_lengths, probs = sample_contract_years(temp_player_array, return_probs=True)
print(c_lengths)
#%%
build_raw_matrix(temp_player_array, prep = _PREP, season = 2017)

#%%
np.random.choice(61, size = 60, replace=False)

#%%

#%%
env = FreeAgencyEnv(persist_params=True)
observations, info = env.reset()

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
real = pd.read_csv("../../initial_code/nba_team_win_percentages.csv")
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