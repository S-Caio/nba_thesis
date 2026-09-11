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
from free_agency.state import LeagueState, new_league_state, initial_endowment
from free_agency.rosters import rebuild_rosters
from free_agency.constants import LeagueConfig
from free_agency.season_sim import generate_exact_nba_schedule

# from free_agency.season_sim import play_season

#%%
lineup_A = np.array([35, 33, 33, 33, 30, 28, 17, 14, 9, 8])
lineup_B = np.sort(lineup_A)
lineup_C = np.array([38, 38, 36, 34, 33, 23, 20, 18, 0, 0])
lineup_D = np.sort(lineup_C)

print(np.sum(lineup_A))
print(len(lineup_A))
print("Lineup C")
print(np.sum(lineup_C))
print(len(lineup_C))

lineup_A = lineup_A / np.sum(lineup_A)
lineup_B = lineup_B / np.sum(lineup_B)
lineup_C = lineup_C / np.sum(lineup_C)
lineup_D = lineup_D / np.sum(lineup_D)

print(lineup_B)
print(lineup_C)
#%%
config = LeagueConfig()
possible_agents = [f"team_{i}" for i in range(30)]
state = new_league_state(config = config, possible_agents = possible_agents)
game_list = generate_exact_nba_schedule(len(state.teams))
state.teams = {team : np.sort(np.random.lognormal(1, 0.5, size = 10))[::-1] for team in state.teams.keys()}

# lineups = {f"team_{i}" : lineup_C if i < 14.5 else lineup_D for i in range(config.n_teams)}
print(state.team_lineups)

def play_season(team_ratings, game_list, noise_scale, pct_played=1):
    wins = np.zeros(len(team_ratings))
    games_played = np.zeros(len(team_ratings))

    n_to_play = round(len(game_list) * pct_played)

    for game_id in range(n_to_play):
        team_a, team_b = game_list[game_id]
        diff = team_ratings[team_a] - team_ratings[team_b]
        noise = np.random.logistic(loc=0.0, scale=noise_scale)

        if (diff + noise) > 0:
            wins[team_a] += 1
        else:
            wins[team_b] += 1

        games_played[team_a] += 1
        games_played[team_b] += 1

    return wins, games_played


def run_game_simulation(state: LeagueState, config: LeagueConfig, game_list):
    """Compute each team's aggregate rating and simulate the season."""
    team_ratings = [state.teams[f"team_{i}"].dot(state.team_lineups[f"team_{i}"]) for i in range(config.n_teams)]
    return play_season(team_ratings, game_list, noise_scale=config.season_noise_scale)


#%%
run_game_simulation(state, config, game_list)
#%%


game_list = [(i, i + 1) if i < 9 else (i, 0) for i in range(10)]
team_ratings = {i : round(np.random.normal(2, 0.5), 2) for i in range(10)}
#%%
def play_season(
    team_ratings,
    game_list,
    noise_scale,
    pct_to_play=1/3,
    wins=None,
    games_played=None,
):
    wins = np.zeros(len(team_ratings)) if wins is None else wins
    games_played = np.zeros(len(team_ratings)) if games_played is None else games_played

    # Number of games already simulated
    n_games_played = int(np.sum(wins))

    # Number of games to simulate in this call
    n_to_play = round(len(game_list) * pct_to_play)

    # Select the next chunk of games
    start = n_games_played
    end = min(start + n_to_play, len(game_list))

    games_to_play = game_list[start:end]

    for team_a, team_b in games_to_play:
        diff = team_ratings[team_a] - team_ratings[team_b]
        noise = np.random.logistic(loc=0.0, scale=noise_scale)

        if diff + noise > 0:
            wins[team_a] += 1
        else:
            wins[team_b] += 1

        games_played[team_a] += 1
        games_played[team_b] += 1

    return wins, games_played



gp_third = np.array([1 if i in [0, 1, 2, 3] else 0 for i in range(10)])
wins_third = np.array([1 if i in [0, 1, 2] else 0 for i in range(10)])
# quarter_are_wins = {i : 1 if i %% 2 == 0 else 0 for i in range(10)}
# quarter_are_wins
# play_season(team_ratings, game_list, noise_scale = 0.1)
play_season(team_ratings, game_list, noise_scale = 0.1, pct_to_play=0.5, wins = wins_third, games_played = gp_third)

#%%
from free_agency.state import LINEUP_OPTIONS

def select_lineup(league, agent, action):
    selected_lineup = LINEUP_OPTIONS[action]
    league.team_lineups[f"team_{agent}"] = selected_lineup

