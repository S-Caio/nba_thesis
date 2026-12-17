"""
plot_lineups.py

Rotation (tanking) choices in a policy rollout (decisions.parquet, written by rollout.py).

effort_weight is the chosen lineup's position in the interpolated family LINEUP_OPTIONS:
0 = MODEL_WORST_LINEUP (minutes to the worst players), 0.5 = flat minutes, 1 = MODEL_BEST_LINEUP.
strength_given_up = rating(best lineup) - rating(chosen lineup), in true-theta units: how much team strength the
choice costs. (It replaces the old pct_strength, a ratio of ratings that blows up when the denominator is near 0.)

Note: at a season's first pick (step 0) win_pct_before is still LAST season's final record.

Usage:  python eval_scripts/plot_lineups.py [--data generated_data/eval] [--out <plot folder>]
"""
import argparse
import datetime
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotnine import (aes, facet_wrap, geom_boxplot, geom_col, geom_errorbar, geom_hline, geom_line, geom_point,
                      geom_text, expand_limits, ggplot, labs, theme_minimal)

project_root = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(project_root / "generated_data/eval"))
ap.add_argument("--out", help="plot folder (default: eval_scripts/generated_plots/<yy_mm_dd>)",
                default=str(project_root / "eval_scripts/generated_plots" / datetime.date.today().strftime("%y_%m_%d")))
_args = ap.parse_args()
DATA = Path(_args.data)
OUT = Path(_args.out) / "lineups"
OUT.mkdir(parents=True, exist_ok=True)
COLOR = "#08306B"
FLAT = 0.5


def save(plot, name, width=8, height=5):
    plot.save(OUT / f"{name}.pdf", width=width, height=height, dpi=300, verbose=False)
    plt.close("all")


df = pd.read_parquet(DATA / "decisions.parquet").dropna(subset=["effort_weight"])
print(f"{len(df)} decisions; share choosing the best lineup: {(df['effort_weight'] == 1).mean():.4f}")

# 1. Distribution of chosen effort. Each bar is labelled with its share, since the best lineup usually dominates.
dist = df["effort_weight"].round(2).value_counts(normalize=True).sort_index().rename_axis("effort").reset_index(
    name="share")
dist["label"] = (100 * dist["share"]).map(lambda v: f"{v:.2f}%")
p = (ggplot(dist, aes("effort", "share"))
     + geom_col(fill=COLOR, width=0.04)
     + geom_text(aes(label="label"), angle=90, va="bottom", ha="center", nudge_y=0.06, size=7)
     + expand_limits(y=1.2)
     + labs(title="Distribution of chosen rotation effort",
            subtitle="0 = minutes to worst players, 0.5 = flat, 1 = minutes to best",
            x="Effort weight", y="Share of picks")
     + theme_minimal())
save(p, "effort_distribution")

# 2. Effort by season and by point in the season (boxplot + mean)
for col, name, xlab in [("season", "effort_by_season", "Season"),
                        ("step_in_season", "effort_by_step", "Decision within season (each covers 1/5 of games)")]:
    d = df.assign(x=df[col].astype(str))
    means = d.groupby("x", as_index=False)["effort_weight"].mean()
    p = (ggplot(d, aes("x", "effort_weight"))
         + geom_boxplot(fill="#6BAFD6", outlier_alpha=0.05, raster=True)
         + geom_point(data=means, color="red", size=2.5)
         + geom_hline(yintercept=FLAT, linetype="dashed", color="grey")
         + labs(title=f"Rotation effort by {xlab.split(' ')[0].lower()}", subtitle="red: mean; dashed: flat minutes",
                x=xlab, y="Effort weight")
         + theme_minimal())
    save(p, name)

# 3. Who chooses each effort level? Boxplots of the team's situation, grouped by effort level
edges = [-0.01, 0.2, 0.4, 0.6, 0.8, 0.99, 1.0]
labels = ["0-0.2", "0.25-0.4", "0.45-0.6", "0.65-0.8", "0.85-0.95", "1 (best)"]
df["effort_level"] = pd.cut(df["effort_weight"], edges, labels=labels)
situ = (df.melt(id_vars="effort_level", value_vars=["win_pct_before", "relative_team_strength", "strength_given_up"],
                var_name="variable", value_name="value"))
n_lab = (situ.groupby(["effort_level", "variable"], observed=True)["value"]
         .agg(n="size", y="max").reset_index())
n_lab["label"] = "n=" + n_lab["n"].astype(str)
p = (ggplot(situ, aes("effort_level", "value"))
     + geom_boxplot(fill="#6BAFD6", outlier_alpha=0.05, raster=True)
     + geom_text(aes(y="y", label="label"), data=n_lab, va="bottom", size=7)
     + facet_wrap("~variable", scales="free_y", ncol=3)
     + labs(title="Team situation at the pick, by chosen effort level",
            subtitle="win% before pick (step 0: last season); relative belief strength; true strength given up",
            x="Effort level", y="")
     + theme_minimal())
save(p, "situation_by_effort_level", width=14, height=5)

# 4. The tanking test: mean effort against win% before the pick, per point in the season
df["win_bin"] = (df["win_pct_before"].clip(0, 0.999) // 0.1) * 0.1 + 0.05
b = df.groupby(["win_bin", "step_in_season"])["effort_weight"].agg(["mean", "std", "size"]).reset_index()
b = b[b["size"] >= 30]
b["se"] = b["std"] / np.sqrt(b["size"])
b["step"] = b["step_in_season"].astype(str)
p = (ggplot(b, aes("win_bin", "mean", color="step"))
     + geom_errorbar(aes(ymin="mean - 1.96*se", ymax="mean + 1.96*se"), width=0.02)
     + geom_line() + geom_point()
     + labs(title="Mean effort by win% before the pick", subtitle="95% CI; bins with n >= 30",
            x="Win % before pick", y="Mean effort weight", color="Decision in season")
     + theme_minimal())
save(p, "effort_vs_winpct")

print(df.groupby("effort_level", observed=True)[["win_pct_before", "strength_given_up"]]
      .agg(["mean", "size"]).to_string())
print(f"Saved plots to {OUT}")
