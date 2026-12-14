#%%
# Builds the exit label from our own single-season RAPM (own_rapm_entries.csv, keyed by NBA player_id),
# merges contracts (for collapse_years / is_rookie), keeps one row per player-season, and writes the table
# the exit model is fitted on: exit_model_data.csv
import pandas as pd
import numpy as np
from IPython.display import display

from names import normalise_text

rapm = pd.read_csv("../data/processed/own_rapm_entries.csv")
rapm = rapm[rapm["player"].notna()].copy()                 # 3 rows have no name, so cannot match a contract

# Exit label: a player's last observed season. The data end in 2017-18, so nobody can be flagged as
# exiting then (censored). Keyed by player_id, so players sharing a name are not mixed up here.
last_season = rapm.groupby("player_id")["season"].transform("max")
rapm["is_player_last_season"] = ((rapm["season"] == last_season) & (rapm["season"] != "2017-18")).astype(int)

rapm["season"] = rapm["season"].str[:4].astype(int)
rapm["player"] = rapm["player"].map(normalise_text)
exit_table = rapm[["player", "player_id", "season", "rapm", "possessions", "age", "is_player_last_season"]]

# Latent talent after season t: theta_filt = E[theta_t | own RAPM up to t] (models/state_space_rating.py
# section 2b). The model input (regression calibration proxy); rapm / possessions are kept for comparison.
theta = pd.read_csv("../data/processed/theta_filtered.csv")
theta["season"] = theta["season"].str[:4].astype(int)
exit_table = exit_table.merge(theta[["player_id", "season", "theta_filt", "P_filt"]],
                              on=["player_id", "season"], how="left", validate="one_to_one")
assert exit_table["theta_filt"].notna().all()

# League-relative talent (user decision 2026-12-11): theta_c = theta_filt minus the season's POSSESSION-WEIGHTED mean
# theta_filt over all players who played. The exit model is fitted on theta_c; the simulation centres its belief
# the same way (free_agency/utils.exit_risk). Computed on the full RAPM table (incl. the 3 rows without a name).
all_played = pd.read_csv("../data/processed/own_rapm_entries.csv")[["player_id", "season", "possessions"]]
all_played["season"] = all_played["season"].str[:4].astype(int)
all_played = all_played.merge(theta[["player_id", "season", "theta_filt"]], on=["player_id", "season"],
                              how="left", validate="one_to_one")
assert all_played["theta_filt"].notna().all()
league_mean = all_played.groupby("season").apply(lambda g: np.average(g["theta_filt"], weights=g["possessions"]))
print("Possession-weighted league mean of theta_filt by season:\n", league_mean.round(3))
exit_table["theta_c"] = exit_table["theta_filt"] - exit_table["season"].map(league_mean)

# League RANK (user request 2026-12-13): theta_pct = percentile of theta_filt within its season among ALL players who
# played (same population as the league mean), unweighted, average rank for ties, rank / n in (0, 1]. Comparison only:
# the exported exit model does NOT use it (STATE_SPACE_RECORD section 18). If a rank model is ever adopted, the
# simulation's free_agency/utils.exit_risk must compute it with this identical formula.
all_played["theta_pct"] = all_played.groupby("season")["theta_filt"].rank(method="average", pct=True)
exit_table = exit_table.merge(all_played[["player_id", "season", "theta_pct"]], on=["player_id", "season"],
                              how="left", validate="one_to_one")

contracts = pd.read_csv("../data/processed/contract_data_merged_cleaned.csv")
contracts = contracts[["season", "player", "collapse_years", "salary_category", "is_rookie"]]

# Contracts are joined by name (the contract table has no NBA player_id)
merge_check = exit_table[exit_table["season"].between(2012, 2017)].merge(
    contracts, on=["player", "season"], how="left", indicator=True)

unmatched_players = merge_check[merge_check["_merge"] == "left_only"]
print(unmatched_players.groupby("season").size())
print("Jump in 2017 season can be attributed to bad record-keeping at sportrac and the introduction of two-way contracts")
# Since two-way contracts aren't available in the simulation, I won't use them in my fitting of the model.
# As such, the model will now drop the players that weren't properly matched

#%%
df = merge_check[merge_check["_merge"] == "both"].copy()

# Duplicates come from two different players sharing a name (e.g. gary payton I/II): both match the same
# contract. HEURISTIC: keep the row with the most possessions (ties: first row, deterministic).
dup_mask = df.duplicated(["player", "season"], keep=False)
print(f"{dup_mask.sum()} rows involved in {df[dup_mask].groupby(['player', 'season']).ngroups} duplicated player-seasons")
display(df.loc[dup_mask, ["player", "player_id", "season", "age", "rapm", "possessions", "theta_filt"]]
          .sort_values(["player", "season"]))

df = (df.sort_values("possessions", ascending=False, kind="stable")
        .drop_duplicates(["player", "season"], keep="first")
        .sort_values(["season", "player"])
        .reset_index(drop=True))

assert not df.duplicated(["player", "season"]).any()
print(f"{len(df)} rows after de-duplication")

df.drop(columns="_merge").to_csv("../data/processed/exit_model_data.csv", index=False)
