"""
plot_draft.py

What is a draft pick worth? Value of draftees by draft slot, from a policy rollout (players.parquet, written by
rollout.py). Only players drafted during the simulation count: the initial league (season 0) is left out.

Value is measured over a FIXED WINDOW of the first WINDOW seasons after the draft (the rookie contract length),
and only for draft classes whose whole window is observed. Episodes are short (10 seasons), so careers are
censored; a fixed window keeps every slot on the same horizon (user decision, 2026-12-12). Seasons after a
draftee leaves the league are absent (they add nothing to the sum and are not in the max).

  peak_rating_by_pick  max of true rating over the window
  sum_rating_by_pick   sum of true ratings over the seasons in the league within the window

Picks 1-5 are shown on their own, later picks are binned. Points are the mean over draftees, bars the
10th-90th percentile of draftee outcomes.

Usage:  python eval_scripts/plot_draft.py [--data generated_data/eval] [--out <plot folder>]
"""
import argparse
import datetime
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotnine import aes, geom_errorbar, geom_point, ggplot, labs, theme_minimal

project_root = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(project_root / "generated_data/eval"))
ap.add_argument("--out", help="plot folder (default: eval_scripts/generated_plots/<yy_mm_dd>)",
                default=str(project_root / "eval_scripts/generated_plots" / datetime.date.today().strftime("%y_%m_%d")))
_args = ap.parse_args()
DATA = Path(_args.data)
OUT = Path(_args.out) / "draft"
OUT.mkdir(parents=True, exist_ok=True)
SIM_COLOR = "#08306B"
WINDOW = 4   # seasons after the draft, = LeagueConfig.rookie_contract_len
PICK_BINS = ([0, 1, 2, 3, 4, 5, 10, 20, 30, 45, 60], ["1", "2", "3", "4", "5", "6-10", "11-20", "21-30", "31-45", "46-60"])

p = pd.read_parquet(DATA / "players.parquet", columns=["episode", "season", "player", "rating", "age", "draft_pick"])
p = p.sort_values(["episode", "player", "season"]).reset_index(drop=True)

# Rows of players who left the league are reused by new players, so a row starts a new person unless age went up
# by exactly 1 AND the draft pick is unchanged.
# HEURISTIC: no person id is recorded. Age alone (as in plot_contracts.py) wrongly links ~4% of draftees to the
# row's previous occupant; adding the pick gives 59.96 draftees per league-season against 60 expected.
g = p.groupby(["episode", "player"])
same_person = g["age"].shift(1).eq(p["age"] - 1) & g["draft_pick"].shift(1).eq(p["draft_pick"])
p["person"] = (~same_person).cumsum()

# Draftees: first seen after season 0 with a pick in 1-60 (61 = undrafted entrant). The draft after season s is
# first seen in the season s + 1 snapshot.
first = p[~same_person]
draftees = first[(first["season"] > 0) & first["draft_pick"].between(1, 60)]
last_season = p["season"].max()
draftees = draftees[draftees["season"] + WINDOW - 1 <= last_season]   # whole window observed
print(f"Draftees with a full {WINDOW}-season window: {len(draftees)} "
      f"(draft classes of seasons {draftees['season'].min()}-{draftees['season'].max()})")

career = p[p["person"].isin(draftees["person"])].merge(
    draftees[["person", "season"]].rename(columns={"season": "draft_season"}), on="person")
career = career[career["season"] < career["draft_season"] + WINDOW]
value = career.groupby("person").agg(peak=("rating", "max"), total=("rating", "sum"), seasons=("rating", "size"))
value = value.join(draftees.set_index("person")["draft_pick"])
value["pick_bin"] = pd.cut(value["draft_pick"], PICK_BINS[0], labels=PICK_BINS[1])


def summary(col):
    s = value.groupby("pick_bin", observed=True)[col]
    return pd.DataFrame({"mean": s.mean(), "q10": s.quantile(0.1), "q90": s.quantile(0.9),
                         "n": s.size()}).reset_index()


for col, name, ylab in [("peak", "peak_rating_by_pick", f"Peak true rating, first {WINDOW} seasons"),
                        ("total", "sum_rating_by_pick", f"Sum of yearly true ratings, first {WINDOW} seasons")]:
    d = summary(col)
    plot = (ggplot(d, aes("pick_bin", "mean"))
            + geom_errorbar(aes(ymin="q10", ymax="q90"), width=0.2, color=SIM_COLOR)
            + geom_point(color=SIM_COLOR, size=2.5)
            + labs(title=f"Value of draftees by draft slot ({ylab.split(',')[0].lower()})",
                   subtitle=f"Players drafted during the simulation, draft classes with all {WINDOW} seasons "
                            "observed; point = mean, bar = 10th-90th percentile",
                   x="Draft pick", y=ylab)
            + theme_minimal())
    plot.save(OUT / f"{name}.pdf", width=9, height=5, verbose=False)
    plt.close("all")
    print(f"\n{ylab}:\n" + d.round(2).to_string(index=False))

print(f"\nMean seasons in the league within the window, by pick:\n"
      + value.groupby("pick_bin", observed=True)["seasons"].mean().round(2).to_string())
print(f"\nSaved plots to {OUT}")
