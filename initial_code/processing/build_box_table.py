#%%
# Adds Basketball-Reference box-score ratings (WS/48, BPM) to our own single-season RAPM panel.
# WS/48 is the main measurement of talent in the state-space model; BPM is kept for reference only.
#
# Input:  ../data/raw/bball_ref_advanced/NBA_2007_2018_advanced_combined.csv  (BBRef advanced, 2006-07 .. 2017-18)
#         ../data/processed/own_rapm_entries.csv                              (built by build_own_rapm.py)
# Output: ../data/processed/own_rapm_box_entries.csv  = RAPM file + ws48, bpm, mp, bbref_id (NaN when unmatched)
#         ws48 = WS/48 x 100 (wins per 4,800 minutes): a pure rescaling, keeps model parameters O(1).
#
# Traded players: BBRef has one row per team plus a season total ("2TM", "3TM", ...). We keep the total.
# Matching: season + normalised name (names.py). HEURISTIC: when a name appears twice in a season on one side,
# age (within 1 year; BBRef age is at Feb 1, NBA bio age at a different date) breaks the tie.
import pandas as pd

from names import normalise_text

BBREF = "../data/raw/bball_ref_advanced/NBA_2007_2018_advanced_combined.csv"
RAPM = "../data/processed/own_rapm_entries.csv"
OUT = "../data/processed/own_rapm_box_entries.csv"

bb = pd.read_csv(BBREF)
bb = bb.rename(columns={"Season": "season", "Player-additional": "bbref_id", "BPM": "bpm", "MP": "mp", "Age": "age_bb"})
bb["ws48"] = 100 * bb["WS/48"]
# one row per player-season: the nTM total if traded, else the single team row
bb["is_total"] = bb["Team"].str.match(r"^\dTM$")
bb = (bb.sort_values("is_total", ascending=False)
        .drop_duplicates(["season", "bbref_id"])[["season", "bbref_id", "Player", "age_bb", "mp", "ws48", "bpm"]])
bb["key"] = bb["Player"].map(normalise_text)

rapm = pd.read_csv(RAPM)
rapm["key"] = rapm["player"].map(normalise_text)

m = rapm.merge(bb, on=["season", "key"], how="left")
# Same name twice in a season (on either side): pair players by closest age, and reject pairs more than 1 year
# apart. Unique names are matched on the name alone: the sources can disagree on birthdates (Dalembert, 2 years).
m["age_gap"] = (m["age"] - m["age_bb"]).abs()
ambiguous = ((m.groupby(["season", "key"])["player_id"].transform("nunique") > 1)
             | (m.groupby(["season", "key"])["bbref_id"].transform("nunique") > 1))
m = m.sort_values("age_gap")
m = m.drop_duplicates(["season", "player_id"])                          # closest BBRef row per RAPM player
taken = m["bbref_id"].notna() & m.duplicated(["season", "bbref_id"])     # BBRef row already used by a closer one
too_far = ambiguous.loc[m.index] & (m["age_gap"] > 1)
print("ambiguous names unmatched (taken by a closer age, or age gap > 1):")
print(m.loc[taken | too_far, ["season", "player", "age", "age_bb"]].to_string())
m.loc[taken | too_far, ["bbref_id", "Player", "age_bb", "mp", "ws48", "bpm"]] = pd.NA
assert len(m) == len(rapm)

matched = m["bpm"].notna()
print(f"\nRAPM player-seasons matched: {matched.sum()} / {len(m)} ({matched.mean():.1%})")
print(f"Possession-weighted match rate: {m.loc[matched, 'possessions'].sum() / m['possessions'].sum():.2%}")
print("\nUnmatched RAPM rows (largest possessions first):")
print(m.loc[~matched, ["season", "player", "age", "possessions"]]
        .sort_values("possessions", ascending=False).head(40).to_string())

used = set(zip(m.loc[matched, "season"], m.loc[matched, "bbref_id"]))
bb_un = bb[[(s, i) not in used for s, i in zip(bb["season"], bb["bbref_id"])]]
print(f"\nUnmatched BBRef rows: {len(bb_un)} / {len(bb)} (largest minutes first):")
print(bb_un.sort_values("mp", ascending=False).head(40)[["season", "Player", "age_bb", "mp"]].to_string())

out = m[list(rapm.columns.drop("key")) + ["bbref_id", "mp", "ws48", "bpm"]].sort_values(["season", "player_id"])
out.to_csv(OUT, index=False)
print("\nwrote", OUT)
