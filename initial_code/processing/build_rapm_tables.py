#%%
# Builds the RAPM tables every model reads:
#   all_rapm_entries.csv  : one row per player-season (DARKO WOWY RAPM + age and draft number from nba_api)
#   lagged_ratings.csv    : (season, next season) pairs for the next-season RAPM model
#   player_exit_table.csv : last-season indicator for the exit model (all seasons)
import pandas as pd
import numpy as np
from IPython.display import display
from nba_api.stats.endpoints import leaguedashplayerbiostats

from names import normalise_text

#%%
seasons_list = [f"{i}-{str(i+1)[2:]}" for i in range(2006, 2018)]

df_list = []
for season in seasons_list:
    # Read RAPM data
    season_table = pd.read_csv(f"../data/raw/rapm_data/darko-wowy-rapm-{season}-season.csv")
    season_table["season"] = season
    season_table["Player"] = [normalise_text(name) for name in season_table["Player"]]

    # Read player bio data
    player_bio = leaguedashplayerbiostats.LeagueDashPlayerBioStats(season=season).get_data_frames()[0]
    player_bio = player_bio[["PLAYER_NAME", "AGE", "DRAFT_NUMBER"]]
    player_bio["PLAYER_NAME"] = [normalise_text(name) for name in player_bio["PLAYER_NAME"]]

    merge_check = season_table.merge(player_bio, how = "outer", left_on="Player", right_on="PLAYER_NAME")
    print(season)
    display(merge_check[merge_check["Player"].isna()])

    merged_table = season_table.merge(player_bio, how = "inner", left_on="Player", right_on="PLAYER_NAME")
    df_list.append(merged_table)

df = pd.concat(df_list)
display(df)
df.to_csv("../data/processed/all_rapm_entries.csv", index = False)

#%%
# Probability to exit the league: flag each player's last observed season.
# Built from EVERY season, including 2006-07. Elsewhere 2006-07 is dropped because the data
# start there: "first season in the data" would wrongly flag established players (Tim Duncan,
# LeBron James) as 2006-07 rookies. Exits don't depend on knowing when a career started, only
# on the last season we see a player, so 2006-07 is valid here and is kept.
# 2017-18 is the opposite case: the data end there, so nobody can be flagged as exiting.
last_season = df.groupby("Player")["season"].max()

exit_df = df.copy()
exit_df["is_player_last_season"] = (
    exit_df["season"].eq(exit_df["Player"].map(last_season))
    & exit_df["season"].ne("2017-18") # Sample stops here so we can't assume all players retired
)

exit_df["is_player_last_season"] = exit_df["is_player_last_season"].astype(int)
exit_df = exit_df.loc[:, ["Player", "WOWY RAPM", "season", "Games", "AGE", "is_player_last_season"]]

exit_df.to_csv("../data/processed/player_exit_table.csv", index = False)

#%%
# Drop 2006-07 before building the lags. Inherited from the rookie split (see fit_primitives.py),
# where 2006-07 must go because the first season in the data is not a real rookie season.
# Consequence for the lag table: no 2006-07 -> 2007-08 pairs, and rapm_lag2 is empty for 2007-08.
df = df[df["season"] != "2006-07"]

#%%
# Lagged ratings: one row per player observed in two consecutive seasons
lag_tables = []

for season_id, season in enumerate(seasons_list):
    print(season)
    if season_id == len(seasons_list) - 1:
        break

    next_season_id = season_id + 1
    next_season = seasons_list[next_season_id]

    season_df = df[df["season"] == season]
    next_season_df = df[df["season"] == next_season][["Player", "AGE", "WOWY RAPM"]]
    next_season_df.columns = ["Player", "age_next_season", "rapm_next"]

    time_df = season_df.merge(next_season_df, on = "Player")
    display(time_df)

    previous_season_id = season_id - 1
    if previous_season_id < 0:
        print(f"Must skip season {season}")
        continue
    previous_season = seasons_list[previous_season_id]

    prev_seas_df = df[df["season"] == previous_season][["Player", "WOWY RAPM"]]
    prev_seas_df.columns = ["Player", "rapm_lag2"]
    time_df = time_df.merge(prev_seas_df, on = "Player", how = "left")
    print("Final time df")
    display(time_df[pd.isna(time_df["rapm_lag2"])].head(10))

    data = pd.DataFrame({
        "season" : season,
        "season_afterwards" : next_season,
        "player" : time_df["Player"],
        "rapm_lag" : time_df["WOWY RAPM"],
        "rapm_lag2" : time_df["rapm_lag2"],
        "age_next" : time_df["age_next_season"],
        "rapm_next" : time_df["rapm_next"],
        "draft_position" : time_df["DRAFT_NUMBER"],
        "possessions" : time_df["Possessions"]
    })

    lag_tables.append(data)

lag_df = pd.concat(lag_tables)
lag_df["age_next"] = lag_df["age_next"].astype(str)
lag_df = lag_df[~(pd.isna(lag_df["rapm_next"]))]
lag_df = lag_df[~(pd.isna(lag_df["rapm_lag"]))]
display(lag_df)

print("Entries with no rapm_lag or rapm_next (should be empty):")
display(lag_df[(pd.isna(lag_df["rapm_lag"])) | pd.isna(lag_df["rapm_next"])])

print("Entries with NaN in rapm_lag2")
display(lag_df[(pd.isna(lag_df["rapm_lag2"]))])

lag_df["missing_lag2"] = np.where(pd.isna(lag_df["rapm_lag2"]) == True, 1, 0)

lag_df = lag_df.drop_duplicates(subset=["season", "player"], keep="last")

lag_df.to_csv("../data/processed/lagged_ratings.csv", index = False)
