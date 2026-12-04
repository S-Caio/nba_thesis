#%%
import pandas as pd
import numpy as np
from plotnine import *
import re

#%%
# ---------------- CONFIG ----------------
INPUT_CSV = "../data/raw/contracts/contract_data.csv"
OUTPUT_CSV = "../data/raw/contracts/contract_snapshot.csv"
WAIVED_CSV = "../data/raw/contracts/waived_data.csv"
WAIVE_WINDOW_DAYS = 90     # waived within this many days of signing => drop the contract

# Contract types to keep. Excludes Two-way, Exhibit 10 (camp invites), 10-day.
# "Minimum" and "Rookie" are real standard NBA contracts, so they stay in.
KEEP_TYPES = ["Standard", "Minimum", "Rookie"]

# Is the scraped `salary` column the TOTAL contract value or the ANNUAL salary?
# Check the printout in the "salary sanity check" cell below, then set this.
SALARY_IS_TOTAL = True

FIRST_SEASON, LAST_SEASON = 2006, 2018   # season = year the season starts (2006 = 2006-07)

#%%
# ---------------- LOAD & FILTER ----------------
df = pd.read_csv(INPUT_CSV)
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]          # drop stray index column
df = df[df["contract_type"].isin(KEEP_TYPES)].copy()

print(df["position"].value_counts(dropna=False))   # check what else is in here

is_coach = df["position"].fillna("").str.contains(r"\bCOA\b", regex=True)
print(f"Removing {is_coach.sum()} coach rows")
df = df[~is_coach].copy()


def parse_contract_length(description):
    """
    Extract contract duration.

    Examples:
    1 year contract -> 1
    2 year contract -> 2
    4 years contract -> 4
    """

    if not description:
        return None

    patterns = [
        r'\b(\d+)\s*[- ]?year\b',
        r'\b(\d+)\s*[- ]?yr\b',
        r'\b(\d+)\s*[- ]?years\b',
    ]

    for pattern in patterns:
        match = re.search(pattern, description, re.IGNORECASE)

        if match:
            return int(match.group(1))

    return None

df["contract_length"] = df["contract_length"].fillna(
    df["raw_description"].apply(parse_contract_length)
)

# After inspecting the missing salary categories, it seems like most are small players with small contracts
# I will then fill it in with 1,000,000 as the contract amount
df["salary"] = df["salary"].fillna(1000000)

#%%
print(df[df["player"].str.contains("Jonas Valanciunas")])
#%%
df.to_csv("../data/raw/contracts/contract_data_clean.csv", index=False)

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["contract_length"] = pd.to_numeric(df["contract_length"], errors="coerce")
df["salary"] = pd.to_numeric(df["salary"], errors="coerce")
df = df.dropna(subset=["date", "player", "salary", "contract_length"])
df = df[df["contract_length"] >= 1].copy()                     # drop <1 year contracts
df["contract_length"] = df["contract_length"].astype(int)
df["is_extension"] = df["is_extension"].fillna(False).astype(bool)

# Stable player key (player_url is unique, names are not)
df["player_id"] = df["player_url"].fillna(df["player"])
#%%
df[df["player"].str.contains("Dillon Brooks")]
#%%
# getting rid of waived players

waived = pd.read_csv(WAIVED_CSV)
waived = waived.loc[:, ~waived.columns.str.startswith("Unnamed")]
waived["date"] = pd.to_datetime(waived["date"], errors="coerce")
waived["player_id"] = waived["player_url"].fillna(waived["player"])
waived = (waived.dropna(subset=["date"])
                [["player_id", "team_abbr", "date"]]
                .rename(columns={"date": "waived_date"}))

# Sanity check: player_url should be in the same format in both scrapes
overlap = waived["player_id"].isin(df["player_id"]).mean()
print(f"{overlap:.1%} of waived player_ids also appear in the contract data")

df = df.reset_index(drop=True)
df["_row"] = df.index

# Match each non-extension contract to waivers by the SAME player and SAME team,
# on or after the signing date, within the window
cand = (df.loc[~df["is_extension"], ["_row", "player_id", "team_abbr", "date"]]
          .merge(waived, on=["player_id", "team_abbr"], how="inner"))
cand["days_to_waive"] = (cand["waived_date"] - cand["date"]).dt.days
cand = cand[cand["days_to_waive"].between(0, WAIVE_WINDOW_DAYS)]
days = cand.groupby("_row")["days_to_waive"].min()      # earliest waiver per contract

short = df["_row"].isin(days.index)
print(f"Dropping {short.sum()} contracts signed then waived within {WAIVE_WINDOW_DAYS} days")
print(df.loc[short, "contract_type"].value_counts())
print(df.loc[short, "contract_length"].value_counts().sort_index())
print(days.describe())

# display(df.loc[short, ["player", "team_abbr", "date", "contract_type",
#                        "contract_length", "salary"]]
#           .assign(days_to_waive=days.reindex(df.index[short]).values)
#           .sort_values("salary", ascending=False)
#           .head(20))      # largest dropped deals: check these aren't real contracts

df = df[~short].drop(columns="_row").copy()
#%%
# Cleaning up bad contract record-keeping
# display(df[df["salary"] / 1e8 > 1])

# Hilton Armstrong correction
df.loc[(df["player"] == "Hilton Armstrong") & (df["salary"] > 1e8), "salary"] = 992 * 1e3
df[df["player"] == "Hilton Armstrong"]

# Patricio Garino
df.loc[(df["player"] == "Patricio Garino") & (df["salary"] > 1e8), "salary"] = 1450000
df[df["player"] == "Patricio Garino"]

# Players w/ 1e12 salary
df.loc[df["salary"] / 1e10 > 1, "salary"] /= 1e6
# display(df[df["salary"] / 1e8 > 1])

df.loc[df["player"] == "Jonas Valanciunas", "contract_length"] = 4.0
#%%
# Alex Len's 2017 Qualifying Offer is missing
len_url = "https://www.spotrac.com/nba/player/_/id/13318/alex-len"

# Reuse the player_url / position format already in the data for Len, if present,
# so the player_id matches his other rows
existing = df[df["player"] == "Alex Len"]
if len(existing):
    player_url = existing["player_url"].dropna().iloc[0] if existing["player_url"].notna().any() else len_url
    position = existing["position"].iloc[0]
else:
    player_url, position = len_url, "C"

new_row = {
    "player": "Alex Len",
    "player_url": player_url,
    "player_id": player_url,              # same rule as above: player_url, falling back to name
    "position": position,
    "team": "Phoenix Suns",
    "team_abbr": "PHX",
    "contract_type": "Standard",
    "is_extension": False,
    "date": pd.Timestamp("2017-09-24"),
    "contract_length": 1,
    "salary": 4_200_000,                  # 1 year, so total = annual
    "raw_description": "Signed a 1 year $4.2 million Qualifying Offer with Phoenix (PHX)",
}

# Guard so re-running the cell doesn't add it twice
already = ((df["player"] == "Alex Len") & (df["date"] == new_row["date"])).any()
if not already:
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

df[df["player"] == "Alex Len"]

# Nemanja Bjelica's 2015 contract is missing
existing = df[df["player"] == "Nemanja Bjelica"]
if len(existing):
    player_url = existing["player_url"].dropna().iloc[0] if existing["player_url"].notna().any() else "Nemanja Bjelica"
    position = existing["position"].iloc[0]
else:
    player_url, position = "Nemanja Bjelica", "PF"   # player_id falls back to name, as elsewhere

bjelica_row = {
    "player": "Nemanja Bjelica",
    "player_url": player_url if player_url != "Nemanja Bjelica" else np.nan,
    "player_id": player_url,
    "position": position,
    "team": "Minnesota Timberwolves",
    "team_abbr": "MIN",
    "contract_type": "Standard",
    "is_extension": False,
    "date": pd.Timestamp("2015-07-15"),   # approximate: verify against Spotrac
    "contract_length": 3,
    "salary": 12_000_000,                 # TOTAL value: 3 years x $4M
    "raw_description": "Signed a 3 year $12 million contract with Minnesota (MIN)",
}

already = ((df["player"] == "Nemanja Bjelica") & (df["date"] == bjelica_row["date"])).any()
if not already:
    df = pd.concat([df, pd.DataFrame([bjelica_row])], ignore_index=True)

df[df["player"] == "Nemanja Bjelica"]

# Jonas Valanciunas' 4-year extension is missing
existing = df[df["player"] == "Jonas Valanciunas"]
if len(existing) and existing["player_url"].notna().any():
    player_url = existing["player_url"].dropna().iloc[0]
else:
    player_url = "Jonas Valanciunas"      # player_id falls back to name, as elsewhere
position = existing["position"].iloc[0] if len(existing) else "C"

valanciunas_row = {
    "player": "Jonas Valanciunas",
    "player_url": player_url if player_url != "Jonas Valanciunas" else np.nan,
    "player_id": player_url,
    "position": position,
    "team": "Toronto Raptors",
    "team_abbr": "TOR",
    "contract_type": "Standard",
    "is_extension": True,
    "date": pd.Timestamp("2015-10-31"),   # placeholder: verify against Spotrac
    "contract_length": 4,
    "salary": 60_000_000,                 # TOTAL value: 4 years x $15M
    "raw_description": "Signed a 4 year $60 million contract extension with Toronto (TOR)",
}

already = ((df["player"] == "Jonas Valanciunas") & (df["date"] == valanciunas_row["date"])).any()
if not already:
    df = pd.concat([df, pd.DataFrame([valanciunas_row])], ignore_index=True)

df[df["player"] == "Jonas Valanciunas"]
#%%
# ---------------- SALARY SANITY CHECK ----------------
# parse_salary() grabs the FIRST dollar amount in the description, which could be
# the total or the annual figure. Eyeball these and set SALARY_IS_TOTAL above.
print(df[["player", "contract_length", "salary", "raw_description"]]
      .sample(min(10, len(df)), random_state=0).to_string())
print(df.groupby("contract_length")["salary"].median())
# If SALARY_IS_TOTAL is right, median salary should grow roughly with contract_length.


#%%
# ---------------- START / END SEASONS ----------------
# Signed July-Dec -> that year's season. Signed Jan-Jun -> season already in progress.
df["base_season"] = np.where(df["date"].dt.month >= 7, df["date"].dt.year, df["date"].dt.year - 1)

# Extensions begin AFTER the player's current deal runs out, not on the signing date.
df = df.sort_values(["player_id", "date"]).reset_index(drop=True)
starts = {}
cur_end = {}
for pid, g in df.groupby("player_id", sort=False):
    prev_end = None
    for idx, r in g.iterrows():
        base = int(r["base_season"])
        if r["is_extension"]:
            if prev_end is None:
                s = base + 1                 # prior deal unseen: assume player was in final year
            elif prev_end >= base:
                s = prev_end + 1             # tack on after existing contract --- assumption that doesn't always prove true, like James Harden in 2016
            else:
                s = base                     # prior deal already expired
        else:
            s = base
        starts[idx] = s
        prev_end = s + int(r["contract_length"]) - 1

df["start_season"] = pd.Series(starts)
df["end_season"] = df["start_season"] + df["contract_length"] - 1
df["total_value"] = df["salary"] if SALARY_IS_TOTAL else df["salary"] * df["contract_length"]
df["annual_salary"] = df["total_value"] / df["contract_length"]   # flat-salary assumption

#%%
# ---------------- EXPAND TO CONTRACT-SEASON ROWS ----------------
long = df.loc[df.index.repeat(df["contract_length"])].copy()
long["season"] = long["start_season"] + long.groupby(level=0).cumcount()
long["year_of_contract"] = long["season"] - long["start_season"] + 1

#%%
player = "DeMarre Carroll"

print("RAW / CLEANED CONTRACT DATA")
print(
    df[df["player"].str.contains(player, case=False, na=False)]
    [["player", "player_id", "date", "contract_length",
      "is_extension", "base_season", "start_season", "end_season"]]
)

print("EXPANDED CONTRACT DATA")
print(
    long[long["player"].str.contains(player, case=False, na=False)]
    [["player", "player_id", "date", "season",
      "contract_type", "contract_length", "annual_salary"]]
    .sort_values(["season", "date"])
)

for s in range(FIRST_SEASON, LAST_SEASON + 1):

    asof = pd.Timestamp(year=s + 1, month=10, day=31)

    sub = long[long["date"] <= asof]

    # Inspect DeMarre before dropping duplicates
    if s == 2012:
        print("BEFORE DROP DUPLICATES")
        print(
            sub[sub["player"].str.contains(
                "DeMarre Carroll", case=False, na=False
            )].sort_values(["season", "date"])
        )

    sub = (sub.sort_values("date")
              .drop_duplicates(["player_id", "season"], keep="last"))

    if s == 2012:
        print("AFTER DROP DUPLICATES")
        print(
            sub[sub["player"].str.contains(
                "DeMarre Carroll", case=False, na=False
            )].sort_values(["season", "date"])
        )

    cur = sub[sub["season"] == s].copy()

    if s == 2012:
        print("AFTER SEASON FILTER")
        print(cur[cur["player"].str.contains(
            "DeMarre Carroll", case=False, na=False
        )])
#%%
# ---------------- BUILD SNAPSHOT, ONE SEASON AT A TIME ----------------
# "As of" the end of each season (October 31 of s+1), so mid-season signings and
# in-season extensions are reflected in that season's snapshot.
snaps = []
for s in range(FIRST_SEASON, LAST_SEASON + 1):
    asof = pd.Timestamp(year=s + 1, month=10, day=31)
    sub = long[long["date"] <= asof]
    sub = (sub.sort_values("date")
              .drop_duplicates(["player_id", "season"], keep="last"))  # latest deal wins

    cur = sub[sub["season"] == s].copy()

    fut = (sub[sub["season"] > s]
           .groupby("player_id")
           .agg(years_left=("season", "nunique"),
                future_value=("annual_salary", "sum"),
                committed_through=("season", "max"))
           .reset_index())

    cur = cur.merge(fut, on="player_id", how="left")
    cur["years_left"] = cur["years_left"].fillna(0).astype(int)        # after this season
    cur["future_value"] = cur["future_value"].fillna(0)
    cur["committed_through"] = cur["committed_through"].fillna(s).astype(int)
    snaps.append(cur)

snapshot = pd.concat(snaps, ignore_index=True)

snapshot["is_final_year"] = snapshot["years_left"] == 0
snapshot["total_committed_incl_current"] = snapshot["annual_salary"] + snapshot["future_value"]

snapshot = snapshot[[
    "season", "player", "player_id", "position", "team", "team_abbr",
    "contract_type", "is_extension", "date", "start_season", "end_season",
    "contract_length", "year_of_contract", "annual_salary", "total_value",
    "years_left", "committed_through", "is_final_year",
    "future_value", "total_committed_incl_current",
]].rename(columns={"date": "signed_date", "contract_length": "contract_years"})

snapshot = snapshot.sort_values(["season", "annual_salary"], ascending=[True, False]).reset_index(drop=True)
snapshot.to_csv(OUTPUT_CSV, index=False)
snapshot
#%%
df[df["player"].str.contains("DeMarre")]
# snapshot[snapshot["player"].str.contains("Chris Paul")]
#%%
snapshot[snapshot["player"].str.contains("Aaron Gordon")]

#%%
# ---------------- CHECKS ----------------
print(snapshot.groupby("season").size())                       # players per season
print(snapshot.groupby("season")["annual_salary"].describe())

# Players with more than one row in a season would indicate a bug
assert not snapshot.duplicated(["season", "player_id"]).any()

#%%
snapshot["years_left_incl"] = snapshot["years_left"] + 1 # Include the current season in the calculation

# ---------------- PLOTS ----------------
(ggplot(snapshot, aes(x="factor(season)", fill="factor(years_left_incl)"))
 + geom_bar(position="fill")
 + labs(x="Season", y="Share of players", fill="Years left\nafter season"))

#%%
team_payroll = (snapshot.groupby(["season", "team"])
                .agg(payroll=("annual_salary", "sum"),
                     players=("player_id", "nunique"),
                     avg_years_left=("years_left", "mean"))
                .reset_index())
team_payroll.head()

#%%
# Now I will collapse it all into the 5 contract options I offer in the simulation.
snapshot = snapshot[snapshot["season"] >= 2010] # Data starts being reliable in 2012; I need 2010 for the next script though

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
snapshot["collapse_years"] = snapshot["years_left_incl"].map(contract_length_map)

(ggplot(snapshot, aes(x="factor(season)", fill="factor(collapse_years)"))
 + geom_bar(position="fill")
 + labs(x="Season", y="Share of players", fill="Years left\nafter season"))

#%%
snapshot["annual_salary_adj"] = snapshot["annual_salary"] / 1e6

sim_salaries = np.array([1, 5, 10, 15, 20, 25, 30, 35])

snapshot['salary_category'] = snapshot['annual_salary_adj'].apply(
    lambda x: sim_salaries[np.abs(sim_salaries - x).argmin()]
)

(
    ggplot(snapshot, aes(x = "factor(season)", fill = "factor(salary_category)"))
    + geom_bar(position = "fill")
)
#%%
snapshot.to_csv("../data/raw/contracts/salary_snapshot.csv", index = False)

#%%
snapshot[snapshot["player"].str.contains("Harden")]
