"""
plot_lineups.py

Plots for the interpolated lineup space. The old charts treated rotation choice
as 4 unordered categories (stacked shares of BALANCED_WIN / CONCENTRATED_TANK
/ ...). That shape is wrong now: LINEUP_OPTIONS is an ordered 1-D family, so
`effort_weight` (0 = MODEL_WORST_LINEUP, 0.5 = flat rotation, 1 = MODEL_BEST_LINEUP)
is a continuous response variable, and the interesting questions are about
*level* and *trend*, not categorical share.

Reads generated_data/lineup_data.csv written by track_lineups.py.

A note on interpreting pct_strength: rating is a dot product, so it is linear in
the interpolation weight and pct_strength = floor + w * (1 - floor) for a fixed
roster. Plotting both means "how much of its ceiling is this team deploying"
(pct_strength) and "how much room did its roster even give it" (leverage =
1 - floor) can be read separately; effort_weight is the policy's decision
stripped of roster shape.
"""

import faulthandler
import os

faulthandler.enable()
os.environ.setdefault("MPLBACKEND", "Agg")

import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotnine import (
    aes,
    coord_flip,
    element_text,
    facet_wrap,
    geom_boxplot,
    geom_col,
    geom_errorbar,
    geom_histogram,
    geom_hline,
    geom_line,
    geom_point,
    geom_ribbon,
    geom_smooth,
    geom_tile,
    ggplot,
    labs,
    scale_fill_gradient,
    theme,
    theme_minimal,
)

DATA = "generated_data/lineup_data.csv"
DESTINATION = "eval_scripts/generated_plots/"
MAX_SCATTER_ROWS = 15_000
FLAT = 0.5  # weight at which minutes are equal across the roster

today = datetime.datetime.today().strftime("%d_%m_%y")
os.makedirs(DESTINATION, exist_ok=True)
os.makedirs("generated_data", exist_ok=True)

df = pd.read_csv(DATA)
if "is_valid_lineup" in df:
    df = df[df["is_valid_lineup"]].copy()


def mean_se(frame: pd.DataFrame, by, col: str) -> pd.DataFrame:
    """Mean with a standard error, for ribbons/error bars."""
    g = (
        frame.groupby(by, observed=True)[col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    g["se"] = g["std"] / np.sqrt(g["count"].clip(lower=1))
    g["lo"] = g["mean"] - g["se"]
    g["hi"] = g["mean"] + g["se"]
    return g


def save_plot(plot, stem: str, width: float = 8, height: float = 5) -> None:
    """Save plot to PDF and release Matplotlib figure buffers."""
    plot.save(
        f"{DESTINATION}{stem}_{today}.pdf",
        dpi=150,
        width=width,
        height=height,
    )
    plt.close("all")


# ---------------------------------------------------------------------
# 1. Does the policy use the middle of the space, or only the endpoints?
#    With 21 options this is the first thing to check -- a bang-bang policy
#    means the interpolation is being ignored.
# ---------------------------------------------------------------------
p1 = (
    ggplot(df, aes(x="effort_weight"))
    + geom_histogram(bins=df["lineup_index"].nunique(), fill="#4477aa")
    + geom_hline(yintercept=0, size=0)
    + labs(
        title="Distribution of chosen rotation effort",
        subtitle="0 = minutes to worst players, 0.5 = flat, 1 = minutes to best",
        x="Effort weight",
        y="Picks",
    )
    + theme_minimal()
)
save_plot(p1, "plot_effort_distribution")

# ---------------------------------------------------------------------
# 2. Mean effort by season -- does behaviour drift over a run?
# ---------------------------------------------------------------------
by_season = mean_se(df, "season", "effort_weight")
p2 = (
    ggplot(by_season, aes(x="season", y="mean"))
    + geom_ribbon(aes(ymin="lo", ymax="hi"), alpha=0.25, fill="#4477aa")
    + geom_line(size=1.2, color="#4477aa")
    + geom_point(size=2, color="#4477aa")
    + geom_hline(yintercept=FLAT, linetype="dashed", color="grey")
    + labs(
        title="Mean rotation effort by season",
        subtitle="Dashed line = flat rotation (equal minutes)",
        x="Season",
        y="Mean effort weight (±1 SE)",
    )
    + theme_minimal()
)
save_plot(p2, "plot_effort_by_season")

# ---------------------------------------------------------------------
# 3. Mean effort by point within a season -- do teams pack it in late?
# ---------------------------------------------------------------------
by_step = mean_se(df, "step_in_season", "effort_weight")
p3 = (
    ggplot(by_step, aes(x="step_in_season", y="mean"))
    + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.15, color="#4477aa")
    + geom_line(size=1.2, color="#4477aa")
    + geom_point(size=2.5, color="#4477aa")
    + geom_hline(yintercept=FLAT, linetype="dashed", color="grey")
    + labs(
        title="Mean rotation effort by point within the season",
        x="Decision index within season",
        y="Mean effort weight (±1 SE)",
    )
    + theme_minimal()
)
save_plot(p3, "plot_effort_by_step")

# ---------------------------------------------------------------------
# 4. Full pick distribution over the season, as a heatmap. Replaces the old
#    stacked-share bar chart, which does not scale to 21 ordered options.
# ---------------------------------------------------------------------
heat = (
    df.groupby(["step_in_season", "effort_weight"], observed=True)
    .size()
    .rename("count")
    .reset_index()
)
heat["share"] = heat["count"] / heat.groupby("step_in_season")["count"].transform("sum")
p4 = (
    ggplot(heat, aes(x="step_in_season", y="effort_weight", fill="share"))
    + geom_tile()
    + scale_fill_gradient(low="#f7f7f7", high="#20558a")
    + labs(
        title="Where in the effort space picks land, by point in season",
        x="Decision index within season",
        y="Effort weight",
        fill="Share of picks",
    )
    + theme_minimal()
)
save_plot(p4, "plot_effort_heatmap_by_step")

# Same, across seasons.
heat_s = (
    df.groupby(["season", "effort_weight"], observed=True)
    .size()
    .rename("count")
    .reset_index()
)
heat_s["share"] = heat_s["count"] / heat_s.groupby("season")["count"].transform("sum")
p4b = (
    ggplot(heat_s, aes(x="season", y="effort_weight", fill="share"))
    + geom_tile()
    + scale_fill_gradient(low="#f7f7f7", high="#20558a")
    + labs(
        title="Effort distribution by season",
        x="Season",
        y="Effort weight",
        fill="Share of picks",
    )
    + theme_minimal()
)
save_plot(p4b, "plot_effort_heatmap_by_season")

# ---------------------------------------------------------------------
# 5. The tanking test: effort vs. how the team was doing when it chose.
#    A downward slope = teams deploy less of their roster when losing.
# ---------------------------------------------------------------------
n_buckets = min(3, df["step_in_season"].nunique())
if n_buckets > 1:
    df["season_stage"] = pd.qcut(
        df["step_in_season"],
        q=n_buckets,
        labels=["early", "mid", "late"][:n_buckets],
        duplicates="drop",
    ).astype(str)
else:
    df["season_stage"] = "early"

# Subsample for scatter + LOESS plots to keep O(N^2) smoothing and vector PDF
# rendering fast and memory-safe.
scatter_df = (
    df.sample(n=MAX_SCATTER_ROWS, random_state=42)
    if len(df) > MAX_SCATTER_ROWS
    else df
)

p5 = (
    ggplot(scatter_df, aes(x="win_pct_before_pick", y="effort_weight"))
    + geom_point(alpha=0.05)
    + geom_smooth(method="loess", color="red", se=True)
    + geom_hline(yintercept=FLAT, linetype="dashed", color="grey")
    + facet_wrap("~season_stage")
    + labs(
        title="Rotation effort vs. win % at the moment of the pick",
        subtitle="Split by how early in the season the decision was made",
        x="Win % before pick",
        y="Effort weight",
    )
    + theme_minimal()
)
save_plot(p5, "plot_effort_vs_winpct", width=10, height=5)

# Binned version -- easier to read than loess on a discrete action space.
# Uses numeric midpoints directly (avoids pd.Interval objects in plotnine).
bins = np.linspace(0, 1, 11)
bin_idx = pd.cut(
    df["win_pct_before_pick"], bins=bins, labels=False, include_lowest=True
)
df["win_pct_mid"] = np.where(
    bin_idx.notna(),
    bins[:-1][bin_idx.fillna(0).astype(int)] + 0.05,
    np.nan,
)

binned = mean_se(
    df.dropna(subset=["win_pct_mid"]),
    ["win_pct_mid", "season_stage"],
    "effort_weight",
)
p5b = (
    ggplot(binned, aes(x="win_pct_mid", y="mean", color="season_stage"))
    + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.02)
    + geom_line(size=1.1)
    + geom_point(size=2)
    + geom_hline(yintercept=FLAT, linetype="dashed", color="grey")
    + labs(
        title="Mean effort by win-% bucket and season stage",
        x="Win % before pick",
        y="Mean effort weight (±1 SE)",
        color="Season stage",
    )
    + theme_minimal()
)
save_plot(p5b, "plot_effort_vs_winpct_binned")

# ---------------------------------------------------------------------
# 6. pct_strength: how much of its ceiling each team actually deploys.
# ---------------------------------------------------------------------
strength_step = mean_se(df, ["step_in_season"], "pct_strength")
floor_step = mean_se(df, ["step_in_season"], "pct_strength_floor")
strength_step["series"] = "chosen"
floor_step["series"] = "roster floor (worst lineup)"
combined = pd.concat([strength_step, floor_step], ignore_index=True)

p6 = (
    ggplot(combined, aes(x="step_in_season", y="mean", color="series"))
    + geom_ribbon(aes(ymin="lo", ymax="hi", fill="series"), alpha=0.2, color="none")
    + geom_line(size=1.2)
    + geom_point(size=2)
    + geom_hline(yintercept=1.0, linetype="dashed", color="grey")
    + labs(
        title="Share of maximum roster strength deployed",
        subtitle="Dashed line = MODEL_BEST_LINEUP; gap to the floor is the team's room to manoeuvre",
        x="Decision index within season",
        y="pct_strength (±1 SE)",
        color="",
        fill="",
    )
    + theme_minimal()
)
save_plot(p6, "plot_pct_strength_by_step")

strength_season = mean_se(df, "season", "pct_strength")
p6b = (
    ggplot(strength_season, aes(x="season", y="mean"))
    + geom_ribbon(aes(ymin="lo", ymax="hi"), alpha=0.25, fill="#aa4455")
    + geom_line(size=1.2, color="#aa4455")
    + geom_point(size=2, color="#aa4455")
    + labs(
        title="pct_strength deployed by season",
        x="Season",
        y="Mean pct_strength (±1 SE)",
    )
    + theme_minimal()
)
save_plot(p6b, "plot_pct_strength_by_season")

# ---------------------------------------------------------------------
# 7. pct_strength vs. win % -- the tanking question in strength units
#    rather than action units.
# ---------------------------------------------------------------------
p7 = (
    ggplot(scatter_df, aes(x="win_pct_before_pick", y="pct_strength"))
    + geom_point(alpha=0.05)
    + geom_smooth(method="loess", color="red")
    + facet_wrap("~season_stage")
    + labs(
        title="Deployed strength vs. win % at the moment of the pick",
        x="Win % before pick",
        y="pct_strength",
    )
    + theme_minimal()
)
save_plot(p7, "plot_pct_strength_vs_winpct", width=10, height=5)

# ---------------------------------------------------------------------
# 8. Does roster quality change how hard a team tries? Teams with a big gap
#    between best and worst lineup have more tanking leverage to use.
# ---------------------------------------------------------------------
p8 = (
    ggplot(scatter_df, aes(x="relative_team_strength", y="effort_weight"))
    + geom_point(alpha=0.05)
    + geom_smooth(method="loess", color="red")
    + geom_hline(yintercept=FLAT, linetype="dashed", color="grey")
    + labs(
        title="Rotation effort vs. relative team strength",
        x="Relative team strength (z)",
        y="Effort weight",
    )
    + theme_minimal()
)
save_plot(p8, "plot_effort_vs_team_strength")

p8b = (
    ggplot(scatter_df, aes(x="strength_leverage", y="effort_weight"))
    + geom_point(alpha=0.05)
    + geom_smooth(method="loess", color="red")
    + labs(
        title="Effort vs. how much strength the roster lets a team shed",
        subtitle="Leverage = 1 - pct_strength under the worst lineup",
        x="Strength leverage",
        y="Effort weight",
    )
    + theme_minimal()
)
save_plot(p8b, "plot_effort_vs_leverage")

# ---------------------------------------------------------------------
# 9. Per-team tendencies, ordered by mean effort rather than team name.
# ---------------------------------------------------------------------
by_team = mean_se(df, "team", "effort_weight").sort_values("mean")
by_team["team"] = pd.Categorical(
    by_team["team"], categories=by_team["team"], ordered=True
)
p9 = (
    ggplot(by_team, aes(x="team", y="mean"))
    + geom_col(fill="#4477aa")
    + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.3)
    + geom_hline(yintercept=FLAT, linetype="dashed", color="grey")
    + coord_flip()
    + labs(
        title="Mean rotation effort by team",
        x="Team",
        y="Mean effort weight (±1 SE)",
    )
    + theme_minimal()
    + theme(axis_text_y=element_text(size=6))
)
save_plot(p9, "plot_effort_by_team", width=8, height=8)

# Spread of choices within each team -- a team that always picks the same
# rotation is doing something different from one that modulates.
team_spread_df = df[["team", "effort_weight"]].copy()
team_spread_df["team"] = pd.Categorical(
    team_spread_df["team"], categories=by_team["team"].cat.categories, ordered=True
)
p9b = (
    ggplot(team_spread_df, aes(x="team", y="effort_weight"))
    + geom_boxplot(fill="#4477aa", outlier_alpha=0.1)
    + coord_flip()
    + labs(
        title="Spread of rotation choices within each team",
        x="Team",
        y="Effort weight",
    )
    + theme_minimal()
    + theme(axis_text_y=element_text(size=6))
)
save_plot(p9b, "plot_effort_spread_by_team", width=8, height=8)

# ---------------------------------------------------------------------
# Tidy summary tables alongside the plots.
# ---------------------------------------------------------------------
by_season.to_csv("generated_data/effort_by_season.csv", index=False)
by_step.to_csv("generated_data/effort_by_step.csv", index=False)
by_team.to_csv("generated_data/effort_by_team.csv", index=False)
mean_se(df, "step_in_season", "pct_strength").to_csv(
    "generated_data/pct_strength_by_step.csv", index=False
)
heat.to_csv("generated_data/effort_heatmap_by_step.csv", index=False)

print(f"Saved plots to {DESTINATION}")
print(
    df[["effort_weight", "pct_strength", "pct_strength_floor", "strength_leverage"]].describe()
)