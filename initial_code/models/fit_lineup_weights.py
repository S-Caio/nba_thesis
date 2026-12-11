"""Lineup (minute) weights for the environment's 15 roster slots, fitted from real minutes.

A slot in the environment is a SEASON-LONG role: each team's roster is ranked by belief and the slot weights are
applied all season (free_agency/player_lifecycle.accumulate_possessions). The data analogue is therefore the
season-level minute share by rank within a team-season, not the per-game rank (in a single game the 11th-15th men
usually do not play; over a season they pick up minutes through injuries, rest and trades).

Method: minutes summed per (season, team, player) -> share of the team-season total -> rank within the team-season
-> mean share by rank over all team-seasons. Means, not medians, so the shares add up to the team's minutes.
Ranks 16+ (traded / 10-day players, about 1.4% of minutes) are dropped and the top 15 renormalised, which folds
their minutes proportionally into ranks 1-15.

Run from initial_code/models: python fit_lineup_weights.py
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_SLOTS = 15
MIN_PER_GAME = 240.0          # 5 players x 48 minutes, the regulation team total

d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "data/raw/season_minute_files/*.parquet")))])

# Sanity: team minutes per game are 240 in regulation (more with overtime).
per_game = d.groupby(["game_id", "team"]).minutes.sum()
print(f"team minutes per game: median {per_game.median():.1f}, share of games within 1 min of 240: "
      f"{(per_game.sub(MIN_PER_GAME).abs() < 1).mean():.3f}")

ts = d.groupby(["season", "team", "player_id"]).minutes.sum().reset_index()
ts["share"] = ts.minutes / ts.groupby(["season", "team"]).minutes.transform("sum")
ts["rank"] = ts.groupby(["season", "team"]).share.rank(ascending=False, method="first").astype(int)
shares = ts.pivot_table(index=["season", "team"], columns="rank", values="share", fill_value=0.0)

mean_share = shares.mean()
print(f"team-seasons: {len(shares)}, share of minutes beyond rank {N_SLOTS}: {mean_share.loc[N_SLOTS + 1:].sum():.4f}")

w = mean_share.loc[1:N_SLOTS].to_numpy()
w = w / w.sum()
minutes = w * MIN_PER_GAME

assert len(w) == N_SLOTS and np.all(np.diff(w) <= 0) and np.all(w > 0)
assert np.isclose(minutes.sum(), MIN_PER_GAME), minutes.sum()

print("\nweights:", np.round(w, 5).tolist())
print("minutes per game:", np.round(minutes, 1).tolist(), f"sum = {minutes.sum():.6f}")
by_season = shares.groupby(level="season").mean().loc[:, 1:N_SLOTS] * MIN_PER_GAME
print("\nminutes by rank, per season (stability check):")
print(by_season.round(1).to_string())

out = ROOT / "results/lineup_weights.json"
json.dump({"weights": w.tolist(), "minutes_per_game": minutes.tolist(),
           "source": "season_minute_files 2006-07..2017-18, season-level mean share by rank, top 15 renormalised"},
          open(out, "w"), indent=2)
print(f"\nwritten {out}")
