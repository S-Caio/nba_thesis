#%%
# Merges contracts (salary_snapshot.csv) with the RAPM history and writes the table
# every contract-based model reads: contract_data_merged_cleaned.csv
import difflib
import pandas as pd
import numpy as np

from names import normalise_text

#%%
# ---------- CONTRACTS ----------
contracts = pd.read_csv("../data/raw/contracts/salary_snapshot.csv")
contracts["player"] = contracts["player"].map(normalise_text)

contracts = contracts[[
    "season", "player", "player_id", "contract_type", "year_of_contract",
    "years_left_incl", "collapse_years", "annual_salary_adj",
]]
# contracts = contracts[contracts["season"].between(2011, 2017)]   # 2017 = 2017-18; RAPM ends here
#%%
PLAYER = "david lee"
print(f"{PLAYER} rows")
print(contracts.loc[contracts["player"].str.contains(PLAYER)])
#%%
CAP = {2012: 58.044, 2013: 58.679, 2014: 63.065, 2015: 70.0,
       2016: 94.143, 2017: 99.093, 2018: 101.869}   # $M, please verify
SIM_CAP = 100
sim_salaries = np.array([1, 5, 10, 15, 20, 25, 30, 35])

contracts["cap_share"] = contracts["annual_salary_adj"] / contracts["season"].map(CAP)
contracts["salary_sim"] = contracts["cap_share"] * SIM_CAP
contracts["salary_category"] = contracts["salary_sim"].apply(
    lambda x: sim_salaries[np.abs(sim_salaries - x).argmin()])
contracts = contracts.drop_duplicates(["player", "season"], keep="first")
#%%
# ---------- RAPM HISTORY (all player-seasons, not lagged pairs) ----------
rapm = pd.read_csv("../data/processed/all_rapm_entries.csv")
rapm["player"] = rapm["Player"].map(normalise_text)       # re-normalise with the NEW function
rapm["season_year"] = rapm["season"].str[:4].astype(int)
rapm = rapm.rename(columns={"WOWY RAPM": "rapm", "AGE": "age", "Possessions": "possessions"})
rapm["draft_number"] = pd.to_numeric(rapm["DRAFT_NUMBER"], errors="coerce")
rapm = (rapm.sort_values(["player", "season_year"])
            .drop_duplicates(["player", "season_year"], keep="last"))

# Per-player constants: birth year estimate and draft position
rapm["birth_est"] = rapm["season_year"] - rapm["age"]
player_info = (rapm.groupby("player")
               .agg(birth_est=("birth_est", "median"),
                    draft_number=("draft_number", "min"))
               .reset_index())
player_info["birth_est"] = player_info["birth_est"].round()

#%%
rapm_names = set(rapm["player"].unique())
contract_names = set(contracts["player"].unique())

nomatch = sorted(contract_names - rapm_names)       # contract players with no RAPM name match
print(f"{len(nomatch)} contract names not found in RAPM")

fuzzy_map, ambiguous, no_candidate = {}, {}, []
for n in nomatch:
    cands = difflib.get_close_matches(n, list(rapm_names), n=3, cutoff=0.8)
    # Guard: if the candidate is itself a contract name, it's a different player
    cands = [c for c in cands if c not in contract_names]
    if len(cands) == 1:
        fuzzy_map[n] = cands[0]
    elif len(cands) > 1:
        ambiguous[n] = cands
    else:
        no_candidate.append(n)

print("\nAUTO-MATCHED (review these):")
for k, v in fuzzy_map.items():
    print(f"  {k:30s} -> {v}")
print("\nAMBIGUOUS (resolve by hand in `substitutions`):")
for k, v in ambiguous.items():
    print(f"  {k:30s} -> {v}")
print(f"\nNO CANDIDATE: {len(no_candidate)} names (mostly never-played rookies)")

# Apply
contracts["player"] = contracts["player"].replace(fuzzy_map)

# A remap can create duplicate (player, season) rows; check before dropping
dups = contracts.duplicated(["player", "season"], keep=False)
print(f"\nDuplicates created/remaining: {dups.sum()}")
contracts = contracts.drop_duplicates(["player", "season"], keep="first")

#%%
############## IMPUTING SEASONS THAT APPEAR IN RAPM ONTO CONTRACT DATA ########################
MAX_CARRY = 2          # carry a contract forward at most this many seasons
FIRST, LAST = 2012, 2017
MIN_POSS = 0           # optionally ignore tiny-sample RAPM rows

def fill_missing_from_rapm(contracts, rapm):
    contracts = contracts.copy()
    contracts["imputed"] = False
    contracts["impute_gap"] = 0

    ps = (rapm.loc[rapm["season_year"].between(FIRST, LAST)
                   & (rapm["possessions"] >= MIN_POSS), ["player", "season_year"]]
               .drop_duplicates()
               .rename(columns={"season_year": "season"}))

    added, unfilled = [], []
    for s in range(FIRST, LAST + 1):
        have = set(contracts.loc[contracts["season"] == s, "player"])
        need = set(ps.loc[ps["season"] == s, "player"]) - have

        # latest REAL (non-imputed) contract row within MAX_CARRY seasons before s
        prev = (contracts[(contracts["season"] < s)
                          & (contracts["season"] >= s - MAX_CARRY)
                          & ~contracts["imputed"]
                          & contracts["player"].isin(need)]
                .sort_values("season")
                .drop_duplicates("player", keep="last"))

        new = prev.copy()
        new["impute_gap"] = s - new["season"]
        new["season"] = s
        new["imputed"] = True
        new["year_of_contract"] = new["year_of_contract"] + new["impute_gap"]
        # the contract had expired per the data, so treat as a final year
        new["years_left_incl"] = 1
        new["collapse_years"] = 1
        added.append(new)
        unfilled += [(p, s) for p in need - set(new["player"])]

        contracts = pd.concat([contracts, new], ignore_index=True)

    print(f"Imputed {contracts['imputed'].sum()} player-seasons")
    print(contracts.loc[contracts["imputed"]].groupby("season").size())
    unf = pd.DataFrame(unfilled, columns=["player", "season"])
    print(f"\nIn RAPM but no usable prior contract: {len(unf)}")
    print(unf.groupby("season").size())
    return contracts, unf

contracts, unfilled = fill_missing_from_rapm(contracts, rapm)

# Cap-based columns must be recomputed because the season changed
contracts["cap_share"] = contracts["annual_salary_adj"] / contracts["season"].map(CAP)
contracts["salary_sim"] = contracts["cap_share"] * SIM_CAP
contracts["salary_category"] = contracts["salary_sim"].apply(
    lambda x: sim_salaries[np.abs(sim_salaries - x).argmin()])

assert not contracts.duplicated(["player", "season"]).any()
contracts = contracts[contracts["season"] >= 2012]

#%%
# ---------- MOST RECENT PRIOR OBSERVATION (strictly before season s) ----------
prior = (rapm[["player", "season_year", "rapm", "possessions"]]
         .rename(columns={"season_year": "last_obs_season",
                          "rapm": "rapm_last_obs",
                          "possessions": "poss_last_obs"})
         .sort_values("last_obs_season"))

merged = pd.merge_asof(
    contracts.sort_values("season"), prior,
    left_on="season", right_on="last_obs_season",
    by="player", direction="backward", allow_exact_matches=False,
)
merged = merged.merge(player_info, on="player", how="left")

# ---------- FEATURES ----------
merged["age"] = merged["season"] - merged["birth_est"]
merged["seasons_since_obs"] = merged["season"] - merged["last_obs_season"]

merged["has_lag"]         = merged["seasons_since_obs"] == 1
merged["is_rookie"]       = merged["last_obs_season"].isna()           # no NBA history at all
merged["missing_lag_vet"] = ~merged["has_lag"] & ~merged["is_rookie"]  # injury / absence

# Lagged RAPM: true lag if present, otherwise last known value, otherwise 0 (flag absorbs it)
merged["rapm_lag"] = merged["rapm_last_obs"].fillna(0.0)
merged["draft_number"] = merged["draft_number"].fillna(61)             # undrafted

#%%
# ---------- DIAGNOSTICS ----------
print(merged.groupby("season")[["has_lag", "is_rookie", "missing_lag_vet"]].mean().round(3))
print("Age missing by season:\n", merged.groupby("season")["age"].apply(lambda s: s.isna().mean()).round(3))

# Sanity: rookies should mostly be Rookie-type contracts in year 1 (or minimums)
print(pd.crosstab(merged["is_rookie"], merged["contract_type"]))
print(merged[merged["is_rookie"]]["year_of_contract"].value_counts().head())

# Name mismatches: players with contracts but NO RAPM record anywhere
rapm_names = rapm["player"].unique().tolist()
nomatch = merged.loc[merged["birth_est"].isna(), "player"].unique()
print(f"{len(nomatch)} contract players never found in RAPM data")
for n in nomatch:
    print(f"{n:30s} -> {difflib.get_close_matches(n, rapm_names, n=3, cutoff=0.8)}")

#%%
# merged[(merged["is_rookie"] == False) & (merged["has_lag"] == False) & (merged["missing_lag_vet"] == True)]
# merged[(merged["has_lag"] == False) & (merged["is_rookie"] == False) & (merged[""])]
# Last cleaning
dropped = merged[merged["age"].isna()]
print(f"Dropping {len(dropped)} rows ({len(dropped)/len(merged):.1%}) with no RAPM record")
print(dropped.sort_values("annual_salary_adj", ascending=False).head(20))
# Big salaries in this list are name mismatches, not never-played rookies

fit_df = merged.dropna(subset=["age"]).copy()


assert not fit_df.duplicated(["player", "season"]).any()
assert fit_df[["rapm_lag", "age", "draft_number",
               "salary_category", "collapse_years"]].notna().all().all()

#%%
contract_length_map = {1 : 1,
                        2: 2,
                        3: 3,
                        4:4,
                        5:5,
                        6:5,
                        7:5,
                        8:5,
                        9:5,
                        10:5
                    }
fit_df["year_of_contract_collapse"] = fit_df["year_of_contract"].map(contract_length_map)

fit_df.to_csv("../data/processed/contract_data_merged_cleaned.csv", index = False)
