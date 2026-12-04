#%%
import pandas as pd
import numpy as np
from plotnine import *
from datetime import datetime

today = datetime.today().strftime("%d_%m_%y")
# #%%
# # Setting up dataframe
# START_YEAR = 2006
# END_YEAR = 2018

# df = pd.read_csv("../data/raw/PlayerStatistics.csv")
# # df = pd.read_csv("Games.csv")
# df = df[df["gameType"] == "Regular Season"] # Excludes playoffs
# df["gameDateTimeEst"] = pd.to_datetime(df["gameDateTimeEst"])
# df["year"] = df["gameDateTimeEst"].dt.year
# df = df[(START_YEAR <= df["year"]) & (df["year"] <= END_YEAR)]

# print(f"End year = {df["year"].max()}")
# print(f"Starting year = {df["year"].min()}")

# #%%
# # df.groupby(["gameId", "homeTeamName"])
# # df.groupby(["gameId", "homeTeamName"])
# print(df.columns)
# df["numMinutes"] = df["numMinutes"].fillna(0.0)

# game_rotations = {}
# max_len = 0

# for gid, minu in df.groupby(["gameId", "playerteamName"])["numMinutes"]:
#     len_minu = len(minu)
#     if len_minu > max_len:
#         print(f"Changed max len from {max_len} to {len_minu}")
#         max_len = len_minu

#     game_rotations[gid] = sorted(minu, reverse = True)

# from scipy.stats import mode

# sums = [np.sum(x) for x in game_rotations.values()]
# qplot(sums, geom = "bar")

# #%%
# def fill_out_list(l, target = max_len):
#     while len(l) < target:
#         l.append(0)
#     return l

# game_rotations = {gid : str(fill_out_list(minu)) for gid, minu in game_rotations.items()}
# game_rotations

# # sums = [np.sum()]

# #%%

# minutes_vals = list(game_rotations.values())
# values, counts = np.unique(minutes_vals, return_counts = True)

# # print(values)

# # print("================================")

# d = {value : count for value, count in zip(values, counts)}

# d_sorted = dict(sorted(d.items(), key=lambda item: item[1], reverse=True))
# d_sorted
# # # print(d_sorted)
# # print(d)

#%%
from nba_api.stats.endpoints import boxscoretraditionalv3

def minutes_string_to_decimal(s: str) -> float:
    """
    Convert 'MM:SS' to decimal minutes.
    Example: '37:52' -> 37 + 52/60 ≈ 37.866666...
    """
    if not s or s.isspace():
        return 0
    m, s_part = s.split(":")
    return int(m) + int(s_part) / 60.0

#%%
def get_game_data(game_id):
    box = boxscoretraditionalv3.BoxScoreTraditionalV3(
        game_id=game_id
    )
    data = box.get_dict()

    return data

def build_entry(data, game_id, season):
    rows = []
    for team in ["homeTeam", "awayTeam"]:
        for player in data["boxScoreTraditional"][team]["players"]:
            stats = player["statistics"]
            team_name = data["boxScoreTraditional"][team]["teamSlug"]


            rows.append({
                "season" : season,
                "game_id": game_id,
                "team" : team_name,
                "player_id": player["personId"],
                "player": f'{player["firstName"]} {player["familyName"]}',
                "minutes": minutes_string_to_decimal(stats["minutes"])
            })

    return rows

#%%
from nba_api.stats.endpoints import leaguegamefinder
import time

def get_season_game_ids(season_string: str):
    games = leaguegamefinder.LeagueGameFinder(
        player_or_team_abbreviation="T",
        season_nullable = season_string,
        season_type_nullable="Regular Season",
    )
    g_df = games.league_game_finder_results.get_data_frame()
    return g_df["GAME_ID"].unique().tolist()

START_YEAR = 2006
END_YEAR = 2017
SEASONS = [str(i) + "-" + str(i+1)[-2:] for i in range(START_YEAR, END_YEAR + 1)]


for season in SEASONS:
    print(f"Looking at season {season}")
    season_data = []
    game_ids = get_season_game_ids(season)

    for i, game_id in enumerate(game_ids):
        try:
            data = get_game_data(game_id)
            entry = build_entry(data, game_id, season)
            season_data.extend(entry)
        except Exception as e:
            print(f"ERROR: {game_id} : {e}")

        if i % 100 == 0:
            print(f"  {i}/{len(game_ids)} games")

        if i % 15:
            time.sleep(0.6)

    season_df = pd.DataFrame(season_data)
    print(season_df.head())
    season_df.to_parquet(f"../data/raw/season_minute_files/nba_minutes_{season}.parquet")
    print(f"Completed season {season}")

#%%
all_data = []