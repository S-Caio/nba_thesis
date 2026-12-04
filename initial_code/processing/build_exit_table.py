#%%
# Merges the exit table with contracts (for collapse_years / is_rookie), keeps one row per
# player-season, and writes the table the exit model is fitted on: exit_model_data.csv
import pandas as pd
import numpy as np
from IPython.display import display
from plotnine import qplot

from names import normalise_text

player_exit_table = pd.read_csv("../data/processed/player_exit_table.csv")
player_exit_table["season"] = [int(f"{i[0:4]}") for i in player_exit_table["season"]]
player_exit_table["player"] = player_exit_table["Player"].apply(normalise_text)
display(player_exit_table.head(10))

contracts = pd.read_csv("../data/processed/contract_data_merged_cleaned.csv")
contracts = contracts[["season", "player", "collapse_years", "salary_category", "is_rookie"]]

print(player_exit_table.columns)
print(contracts.columns)


player_exit_subset = player_exit_table[
    player_exit_table["season"].between(2012, 2017)
]

# Indicator to show which players weren't well merged
merge_check = player_exit_subset.merge(
    contracts,
    left_on=["player", "season"],
    right_on=["player", "season"],
    how="left",
    indicator=True
)

# Keep only players without a matching contract
unmatched_players = merge_check[
    merge_check["_merge"] == "left_only"
]

display(unmatched_players.sample(10))
# display(unmatched_players.tail(10))

print(unmatched_players.groupby("season").count())
print(f"Jump in 2017 season can be attributed to bad record-keeping at sportrac and the introduction of two-way contracts")

qplot(unmatched_players["WOWY RAPM"])

# Since two-way contracts aren't available in the simulation, I won't use them in my fitting of the model. 
# As such, the model will now drop the players that weren't properly matched

#%%
GP_COL = "Games"    # <- set to your games-played column; check with print(player_exit_table.columns)

df = merge_check[merge_check["_merge"] == "both"].copy()

# Inspect duplicates before dropping anything
dup_mask = df.duplicated(["player", "season"], keep=False)
print(f"{dup_mask.sum()} rows involved in {df[dup_mask].groupby(['player', 'season']).ngroups} duplicated player-seasons")
display(df.loc[dup_mask, ["player", "season", "AGE", "WOWY RAPM", GP_COL]]
          .sort_values(["player", "season"]).head(20))

# Keep the row with the most games played (ties: first row, deterministic)
df = (df.sort_values(GP_COL, ascending=False, kind="stable")
        .drop_duplicates(["player", "season"], keep="first")
        .sort_values(["season", "player"])
        .reset_index(drop=True))

assert not df.duplicated(["player", "season"]).any()
print(f"{len(df)} rows after de-duplication")

df.drop(columns="_merge").to_csv("../data/processed/exit_model_data.csv", index = False)
