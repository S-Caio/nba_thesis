"""
analyse_episode_data_gt.py

Key plots of the ground-truth policy's behaviour, from the tables written by gather_ground_truth_data.py:
  win_pct_densities_by_season   win% KDE per season: thin = single league-seasons, thick = all episodes pooled,
                                red dashed = real NBA 2006-18 pooled
  effort_distribution_by_season share of picks at each effort level, per season
  effort_by_step                effort per decision within the season (boxplot + mean)
  effort_vs_winpct              mean effort by win% before the pick, per decision within the season
  talent_tube / rapm_tube       true talent and season RAPM over seasons (eval_scripts/tube_plot.py)

effort_weight is the chosen lineup's position in LINEUP_OPTIONS: 0 = minutes to the worst players, 0.5 = flat,
1 = minutes to the best (MODEL_BEST_LINEUP). It takes only the 21 values 0, 0.05, ..., 1, so its distribution is
shown as shares per level, not as a KDE (a KDE would spread mass between levels that cannot be chosen).

Usage (from free_agency_refactor/sim_study/):  python analyse_episode_data_gt.py [--data generated_data/gt]
"""
import argparse
import datetime
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval_scripts"))
from tube_plot import tube
from plotnine import (aes, facet_wrap, geom_boxplot, geom_col, geom_errorbar, geom_hline, geom_line, geom_point,
                      ggplot, labs, theme_minimal)

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(here / "generated_data/gt"))
DATA = Path(ap.parse_args().data)
REAL = here.parent.parent / "initial_code/data/processed/nba_team_historical_percentiles.csv"
REAL_RAPM = here.parent.parent / "initial_code/data/processed/own_rapm_entries.csv"
REAL_SEASONS = ("2006-07", "2017-18")   # estimation window of the talent / exit models (as in plot_league.py)
OUT = here / "generated_plots" / datetime.date.today().strftime("%y_%m_%d")
OUT.mkdir(parents=True, exist_ok=True)

N_TRACES = 100      # league-seasons drawn as thin lines
BANDWIDTH = 0.02    # fixed KDE bandwidth for win% (as in plot_league.py)
FLAT = 0.5
SIM_COLOR, LIGHT, REAL_COLOR = "#08306B", "#6BAFD6", "#C0392B"
rng = np.random.default_rng(0)


def save(plot, name, width=8, height=5):
    plot.save(OUT / f"{name}.pdf", width=width, height=height, verbose=False)
    plt.close("all")


def kde(x, grid):
    """Fixed-bandwidth Gaussian KDE; x has shape (..., n_obs), returns (..., len(grid))."""
    z = (grid[:, None] - x[..., None, :]) / BANDWIDTH
    return np.exp(-0.5 * z**2).mean(axis=-1) / (BANDWIDTH * np.sqrt(2 * np.pi))


ts = pd.read_parquet(DATA / "team_seasons.parquet")
dec = pd.read_parquet(DATA / "decisions.parquet").dropna(subset=["effort_weight"])
real = pd.read_csv(REAL)
real = real[real["Season"].between(*REAL_SEASONS)]
print(f"{ts['episode'].nunique()} episodes, {ts['season'].nunique()} seasons, {len(dec)} decisions -> {OUT}")

# ---------------------------------------------------------------------------------------------------------------
# 1. Win% KDEs by season
# ---------------------------------------------------------------------------------------------------------------
grid = np.linspace(0, 1, 301)
seasons = sorted(ts["season"].unique())
sample = rng.choice(ts["episode"].unique(), size=min(N_TRACES, ts["episode"].nunique()), replace=False)
rows = []
for s in seasons:
    x = ts[(ts["season"] == s) & ts["episode"].isin(sample)].pivot(index="episode", columns="team", values="win_pct")
    rows.append(pd.DataFrame({"season": s, "episode": np.repeat(x.index, len(grid)),
                              "win_pct": np.tile(grid, len(x)), "density": kde(x.to_numpy(), grid).ravel()}))
ep_dens = pd.concat(rows)
pooled = pd.concat([pd.DataFrame({"season": s, "win_pct": grid,
                                  "density": kde(ts.loc[ts["season"] == s, "win_pct"].to_numpy(), grid)})
                    for s in seasons])
real_dens = pd.DataFrame({"win_pct": grid, "density": kde(real["WinPCT"].to_numpy(), grid)})
p = (ggplot()
     + geom_line(aes("win_pct", "density", group="episode"), data=ep_dens, color=LIGHT, alpha=0.1, size=0.9)
     + geom_line(aes("win_pct", "density"), data=pooled, color=SIM_COLOR, size=1.5)
     + geom_line(aes("win_pct", "density"), data=real_dens, color=REAL_COLOR, linetype="dashed", size=1)
     + facet_wrap("~season", nrow=2, labeller="label_both")
     + labs(title="Win% distribution by season (ground-truth policy)",
            subtitle="thin: single league-seasons; thick: all episodes pooled; red dashed: real NBA 2006-18 pooled",
            x="Win %", y="Density")
     + theme_minimal())
save(p, "win_pct_densities_by_season", width=16, height=8)

# ---------------------------------------------------------------------------------------------------------------
# 2. Effort distribution by season (shares per level)
# ---------------------------------------------------------------------------------------------------------------
dec["effort"] = dec["effort_weight"].round(2)
dist = (dec.groupby("season")["effort"].value_counts(normalize=True).rename("share").reset_index())
p = (ggplot(dist, aes("effort", "share"))
     + geom_col(fill=SIM_COLOR, width=0.04)
     + geom_hline(yintercept=0, color="grey")
     + facet_wrap("~season", nrow=2, labeller="label_both")
     + labs(title="Distribution of chosen rotation effort by season (ground-truth policy)",
            subtitle="0 = minutes to worst players, 0.5 = flat, 1 = minutes to best",
            x="Effort weight", y="Share of picks")
     + theme_minimal())
save(p, "effort_distribution_by_season", width=16, height=8)

# ---------------------------------------------------------------------------------------------------------------
# 3. Effort by decision within the season
# ---------------------------------------------------------------------------------------------------------------
d = dec.assign(step=dec["step_in_season"].astype(str))
means = d.groupby("step", as_index=False)["effort_weight"].mean()
p = (ggplot(d, aes("step", "effort_weight"))
     + geom_boxplot(fill=LIGHT, outlier_alpha=0.05)
     + geom_point(data=means, color="red", size=2.5)
     + geom_hline(yintercept=FLAT, linetype="dashed", color="grey")
     + labs(title="Rotation effort by decision within the season", subtitle="red: mean; dashed: flat minutes",
            x="Decision within season (each covers 1/5 of games)", y="Effort weight")
     + theme_minimal())
save(p, "effort_by_step")

# ---------------------------------------------------------------------------------------------------------------
# 4. Tanking test: mean effort against win% before the pick (step 0: still last season's record)
# ---------------------------------------------------------------------------------------------------------------
dec["win_bin"] = (dec["win_pct_before"].clip(0, 0.999) // 0.1) * 0.1 + 0.05
b = dec.groupby(["win_bin", "step_in_season"])["effort_weight"].agg(["mean", "std", "size"]).reset_index()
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

# ---------------------------------------------------------------------------------------------------------------
# 5. Talent and RAPM tubes (as eval_scripts/plot_league.py: RAPM recentred in the second panel, since real RAPM
#    has mean exactly 0 each season by the ridge's sum-zero normalisation)
# ---------------------------------------------------------------------------------------------------------------
players = pd.read_parquet(DATA / "players.parquet")
save(tube(players, "rating", "True talent over seasons, all players in the pool (ground-truth policy)",
          "theta (RAPM scale)"), "talent_tube", width=9, height=5.5)
if (DATA / "rapm.parquet").exists():   # written by rollout.py since 2026-12-14
    rapm = pd.read_parquet(DATA / "rapm.parquet")
    centred = rapm.assign(rapm=rapm["rapm"] - rapm.groupby(["episode", "season"])["rapm"].transform("mean"))
    both = pd.concat([rapm.assign(panel="raw"), centred.assign(panel="recentred to mean 0 per league-season")])
    real_rapm = pd.read_csv(REAL_RAPM).query("season >= @REAL_SEASONS[0] and season <= @REAL_SEASONS[1]")
    save(tube(both, "rapm", "Season RAPM of players who played: simulated vs real (ground-truth policy)",
              "RAPM (points per 100 poss.)", real=real_rapm.rename(columns={"rapm": "value"})),
         "rapm_tube", width=13, height=5.5)

# ---------------------------------------------------------------------------------------------------------------
# Summary printed to the log
# ---------------------------------------------------------------------------------------------------------------
print(f"\nShare of picks at the best lineup (effort 1): {(dec['effort'] == 1).mean():.3f}; "
      f"below flat (< 0.5): {(dec['effort'] < FLAT).mean():.3f}; mean effort {dec['effort_weight'].mean():.3f}")
print("Mean effort by season:\n" + dec.groupby("season")["effort_weight"].mean().round(3).to_string())
print(f"sd of win% within a league-season: sim {ts.groupby(['episode', 'season'])['win_pct'].std().mean():.3f}, "
      f"real {real.groupby('Season')['WinPCT'].std().mean():.3f}")
print(f"Saved plots to {OUT}")
