"""
plot_league.py

League-level diagnostics of a policy rollout (tables written by rollout.py). Answers:
  win_pct/      What do season win% distributions look like, and how do they compare with the real NBA?
                How balanced is the league (Noll-Scully, Gini), and how persistent is team quality (rank correlation)?
  calibration/  Do the expected wins implied by ratings match realised wins? (true ratings: a code check, since
                the simulator *is* logistic(rating gap); beliefs: how predictable outcomes are to the teams)
  talent/       Does the talent pool drift, explode or stay stable? Is talent concentrating on few teams?
  salary/       How many teams go over the cap and over the tax line?

Most figures show season on the x-axis: thin lines are individual episodes (a random sample), the thick line is the
mean over all episodes, and the shaded band / dashed line is the real NBA over the estimation window
(2006-07 to 2017-18, the seasons the talent and exit models are fit on)
where a comparable number exists.

Usage:  python eval_scripts/plot_league.py [--data generated_data/eval] [--out <plot folder>]
"""
import argparse
import datetime
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tube_plot import tube
from plotnine import (aes, annotate, element_text, facet_wrap, geom_abline, geom_boxplot, geom_errorbar,
                      geom_hline, geom_line, geom_point, geom_rect, ggplot, labs, scale_color_manual, theme,
                      theme_minimal)

project_root = Path(__file__).resolve().parent.parent
_ap = argparse.ArgumentParser()
_ap.add_argument("--data", default=str(project_root / "generated_data/eval"))
_ap.add_argument("--out", help="plot folder (default: eval_scripts/generated_plots/<yy_mm_dd>)",
                 default=str(project_root / "eval_scripts/generated_plots" / datetime.date.today().strftime("%y_%m_%d")))
_args = _ap.parse_args()
DATA = Path(_args.data)
REAL = project_root.parent / "initial_code/data/processed/nba_team_historical_percentiles.csv"
REAL_RAPM = project_root.parent / "initial_code/data/processed/own_rapm_entries.csv"
REAL_SEASONS = ("2006-07", "2017-18")   # estimation window of the talent / exit models
REAL_LABEL = "real NBA 2006-18"
# Relocated / renamed franchises, so season-to-season pairs (rank persistence) follow the franchise
FRANCHISE = {"Seattle SuperSonics": "Oklahoma City Thunder", "New Jersey Nets": "Brooklyn Nets",
             "New Orleans/Oklahoma City Hornets": "New Orleans Pelicans", "New Orleans Hornets": "New Orleans Pelicans",
             "Charlotte Bobcats": "Charlotte Hornets", "Los Angeles Clippers": "LA Clippers"}
OUT = Path(_args.out)

N_TRACES = 100           # episodes drawn as thin lines
BANDWIDTH = 0.02         # fixed KDE bandwidth for win% densities (as in monte_carlo_diagnostics.py)
GAMES = 82
SALARY_CAP, TAX_LINE = 100.0, 120.0     # LeagueConfig.salary_cap, LeagueConfig.luxury_tax_threshold
TOP_N_PLAYERS, TOP_K_TEAMS = 30, 5
SIM_COLOR, REAL_COLOR = "#08306B", "#C0392B"

rng = np.random.default_rng(0)


def save(plot, sub, name, width=8, height=5):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
    plot.save(OUT / sub / f"{name}.pdf", width=width, height=height, verbose=False)
    plt.close("all")


def gini(x):
    """Same formula as initial_code/data_collection/download_data.py::calculate_gini."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return 2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum()) - (n + 1) / n


def traces(per_ep, y, title, ylab, real=None, facet=None):
    """Episode traces + all-episode mean over seasons. per_ep has columns episode, season, y (and facet).
    real: (lo, hi, mean) of the real-NBA value, drawn as a band and a dashed line."""
    keys = ["season"] + ([facet] if facet else [])
    sample = rng.choice(per_ep["episode"].unique(), size=min(N_TRACES, per_ep["episode"].nunique()), replace=False)
    thin = per_ep[per_ep["episode"].isin(sample)]
    mean = per_ep.groupby(keys, as_index=False)[y].mean()
    p = ggplot(per_ep, aes("season", y))
    if real is not None:
        lo, hi, mid = real
        p += geom_rect(aes(xmin=-0.5, xmax=per_ep["season"].max() + 0.5, ymin=lo, ymax=hi),
                       data=pd.DataFrame({"x": [0]}), inherit_aes=False, fill=REAL_COLOR, alpha=0.12)
        p += geom_hline(yintercept=mid, color=REAL_COLOR, linetype="dashed")
    p += geom_line(aes(group="episode"), data=thin, color="#6BAFD6", alpha=0.15, size=0.4)
    p += geom_line(data=mean, color=SIM_COLOR, size=1.6)
    p += geom_point(data=mean, color=SIM_COLOR, size=2)
    if facet:
        p += facet_wrap(f"~{facet}", scales="free_y")
    sub = "thin: episodes; thick: mean" + (f"; red: {REAL_LABEL} (range, mean)" if real is not None else "")
    return p + labs(title=title, subtitle=sub, x="Season", y=ylab) + theme_minimal()


def kde(x, grid):
    """Fixed-bandwidth Gaussian KDE; x has shape (..., n_obs), returns (..., len(grid))."""
    z = (grid[:, None] - x[..., None, :]) / BANDWIDTH
    return np.exp(-0.5 * z**2).mean(axis=-1) / (BANDWIDTH * np.sqrt(2 * np.pi))


# ---------------------------------------------------------------------------------------------------------------
ts = pd.read_parquet(DATA / "team_seasons.parquet")
dec = pd.read_parquet(DATA / "decisions.parquet")
players = pd.read_parquet(DATA / "players.parquet")
real = pd.read_csv(REAL)
real = real[real["Season"].between(*REAL_SEASONS)].assign(Team=lambda d: d["Team"].replace(FRANCHISE))
print(f"{ts['episode'].nunique()} episodes, {ts['season'].nunique()} seasons -> {OUT}")

# ===============================================================================================================
# 1. Win% densities by season
# ===============================================================================================================
grid = np.linspace(0, 1, 301)
seasons = sorted(ts["season"].unique())
wide = ts.sort_values(["episode", "season", "team"])
sample = rng.choice(ts["episode"].unique(), size=min(N_TRACES, ts["episode"].nunique()), replace=False)
rows = []
for s in seasons:
    x = wide[(wide["season"] == s) & wide["episode"].isin(sample)].pivot(index="episode", columns="team",
                                                                          values="win_pct")
    dens = kde(x.to_numpy(), grid)
    rows.append(pd.DataFrame({"season": s, "episode": np.repeat(x.index, len(grid)),
                              "win_pct": np.tile(grid, len(x)), "density": dens.ravel()}))
ep_dens = pd.concat(rows)
pooled = pd.concat([pd.DataFrame({"season": s, "win_pct": grid,
                                  "density": kde(ts.loc[ts["season"] == s, "win_pct"].to_numpy(), grid)})
                    for s in seasons])
real_dens = pd.DataFrame({"win_pct": grid, "density": kde(real["WinPCT"].to_numpy(), grid)})
p = (ggplot()
     + geom_line(aes("win_pct", "density", group="episode"), data=ep_dens, color="#6BAFD6", alpha=0.08, size=0.4)
     + geom_line(aes("win_pct", "density"), data=pooled, color=SIM_COLOR, size=1.5)
     + geom_line(aes("win_pct", "density"), data=real_dens, color=REAL_COLOR, linetype="dashed", size=1)
     + facet_wrap("~season", nrow=2, labeller="label_both")
     + labs(title="Win% distribution by season",
            subtitle=f"thin: single league-seasons; thick: all episodes pooled; red dashed: {REAL_LABEL} pooled",
            x="Win %", y="Density")
     + theme_minimal())
save(p, "win_pct", "densities_by_season", width=16, height=8)

# ===============================================================================================================
# 2. Competitive balance: Noll-Scully and Gini of win%
# ===============================================================================================================
ideal_sd = 0.5 / np.sqrt(GAMES)   # sd of win% if every game were a coin flip
balance = (ts.groupby(["episode", "season"])["win_pct"]
           .agg(noll_scully=lambda w: w.std(ddof=0) / ideal_sd, gini=gini).reset_index())
real_bal = (real.groupby("Season")["WinPCT"]
            .agg(noll_scully=lambda w: w.std(ddof=0) / ideal_sd, gini=gini).reset_index())


def band(v):
    return v.min(), v.max(), v.mean()


save(traces(balance, "noll_scully", "Competitive balance: Noll-Scully ratio",
            "sd(win%) / (0.5/sqrt(82))   (1 = pure coin flips)", real=band(real_bal["noll_scully"])),
     "win_pct", "noll_scully")
save(traces(balance, "gini", "Inequality of win% (Gini)", "Gini of win%", real=band(real_bal["gini"])),
     "win_pct", "gini")

# ===============================================================================================================
# 3. Rank persistence: Spearman correlation of a team's win% between season t and t+k
# ===============================================================================================================
win_wide = ts.pivot_table(index=["episode", "team"], columns="season", values="win_pct")
ranks = win_wide.groupby(level="episode").rank()   # within-league ranks per season
persist = []
for lag in (1, 2, 3):
    for s in seasons[:-lag]:
        r = ranks[[s, s + lag]].groupby(level="episode").corr().xs(s, level=1)[s + lag]
        persist.append(pd.DataFrame({"episode": r.index, "season": s, "lag": f"lag {lag}", "rho": r.values}))
persist = pd.concat(persist, ignore_index=True)

real_seasons = sorted(real["Season"].unique())
real_wide = real.pivot_table(index="Team", columns="Season", values="WinPCT")
real_rho = {lag: [real_wide[a].rank().corr(real_wide[b].rank())
                  for a, b in zip(real_seasons[:-lag], real_seasons[lag:])] for lag in (1, 2, 3)}
real_rho_df = pd.DataFrame([{"lag": f"lag {k}", "lo": min(v), "hi": max(v), "mid": np.mean(v)}
                            for k, v in real_rho.items()])

p = traces(persist, "rho", "Persistence of team quality: rank correlation of win% between seasons t and t+k",
           "Spearman rho", facet="lag")
p += geom_rect(aes(xmin=-0.5, xmax=max(seasons) - 0.5, ymin="lo", ymax="hi"), data=real_rho_df,
               inherit_aes=False, fill=REAL_COLOR, alpha=0.12)
p += geom_hline(aes(yintercept="mid"), data=real_rho_df, color=REAL_COLOR, linetype="dashed")
p += labs(subtitle=f"x = first season of the pair; red: {REAL_LABEL} pairs (range, mean)")
save(p, "win_pct", "rank_persistence", width=12, height=5)

# ===============================================================================================================
# 4. Calibration of the game model
# ===============================================================================================================
long = pd.concat([
    pd.DataFrame({"ratings": "true talent", "expected": dec["exp_wins_true"] / dec["games"],
                  "realised": dec["wins"] / dec["games"]}),
    pd.DataFrame({"ratings": "league belief", "expected": dec["exp_wins_belief"] / dec["games"],
                  "realised": dec["wins"] / dec["games"]}),
])
long["bin"] = pd.cut(long["expected"], np.linspace(0, 1, 21), labels=False)
rel = (long.groupby(["ratings", "bin"])
       .agg(expected=("expected", "mean"), realised=("realised", "mean"), sd=("realised", "std"),
            n=("realised", "size")).reset_index())
rel["se"] = rel["sd"] / np.sqrt(rel["n"])
rel = rel[rel["n"] >= 30]
p = (ggplot(rel, aes("expected", "realised"))
     + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey")
     + geom_errorbar(aes(ymin="realised - 1.96*se", ymax="realised + 1.96*se"), width=0.01, color=SIM_COLOR)
     + geom_point(aes(size="n"), color=SIM_COLOR)
     + facet_wrap("~ratings")
     + labs(title="Reliability of expected win% (one point = bin of team x 1/5-season chunks)",
            subtitle="true talent: checks the bookkeeping (the simulator is logistic(gap));"
                     " belief: how predictable outcomes are to teams",
            x="Expected win% (sum of game win probabilities / games)", y="Realised win% (95% CI)")
     + theme_minimal())
save(p, "calibration", "reliability", width=11, height=5)

season_cal = pd.concat([
    pd.DataFrame({"ratings": "true talent", "expected": ts["exp_wins_true"], "wins": ts["wins"]}),
    pd.DataFrame({"ratings": "league belief", "expected": ts["exp_wins_belief"], "wins": ts["wins"]}),
])
r2 = season_cal.groupby("ratings").apply(
    lambda g: 1 - np.sum((g["wins"] - g["expected"])**2) / np.sum((g["wins"] - g["wins"].mean())**2),
    include_groups=False)
cal_sample = season_cal.sample(n=min(20_000, len(season_cal)), random_state=0)
p = (ggplot(cal_sample, aes("expected", "wins"))
     + geom_point(alpha=0.05, size=0.6, color=SIM_COLOR)
     + geom_abline(slope=1, intercept=0, color=REAL_COLOR)
     + facet_wrap("~ratings")
     + labs(title="Season wins vs expected wins",
            subtitle="R^2 (1 - SSE/SST, against the 45-degree line): "
                     + ", ".join(f"{k} {v:.2f}" for k, v in r2.items()),
            x="Expected wins", y="Actual wins")
     + theme_minimal())
save(p, "calibration", "season_wins_vs_expected", width=11, height=5)
binomial_sd = np.sqrt((ts["exp_wins_true"] * (1 - ts["exp_wins_true"] / GAMES)).mean())
print(f"\nCalibration: season R^2 {r2.round(3).to_dict()}; sd(wins - expected | true) = "
      f"{(ts['wins'] - ts['exp_wins_true']).std():.2f} (binomial approx. {binomial_sd:.2f})")
print(f"sd of win% within a league-season: sim {ts.groupby(['episode', 'season'])['win_pct'].std().mean():.3f}, "
      f"real {real.groupby('Season')['WinPCT'].std().mean():.3f}")

# ===============================================================================================================
# 5. Talent evolution
# ===============================================================================================================
players["rostered"] = players["team"] >= 0
players["belief_error"] = players["belief"] - players["rating"]


def quantile_table(frame, label):
    return (frame.groupby(["episode", "season"])["rating"]
            .agg(p10=lambda r: r.quantile(0.1), p50="median", p90=lambda r: r.quantile(0.9), max="max")
            .reset_index().melt(id_vars=["episode", "season"], var_name="stat", value_name="theta")
            .assign(pool=label))


talent = pd.concat([quantile_table(players, "all players"), quantile_table(players[players["rostered"]], "rostered")])
talent["stat"] = pd.Categorical(talent["stat"], ["p10", "p50", "p90", "max"])
for pool, g in talent.groupby("pool"):
    save(traces(g, "theta", f"True talent over seasons ({pool})", "theta (RAPM scale)", facet="stat"),
         "talent", f"talent_quantiles_{pool.replace(' ', '_')}", width=10, height=7)

# Tubes. theta: how the whole pool's talent trends (no real counterpart: real theta is unobserved).
# RAPM: simulated vs real, like for like (players who played that season). Real RAPM has mean exactly 0 each season
# (ridge sum-zero normalisation), so the second panel subtracts each simulated league-season's mean RAPM likewise.
save(tube(players, "rating", "True talent over seasons, all players in the pool", "theta (RAPM scale)"),
     "talent", "talent_tube", width=9, height=5.5)
if (DATA / "rapm.parquet").exists():   # written by rollout.py since 2026-12-14
    rapm = pd.read_parquet(DATA / "rapm.parquet")
    centred = rapm.assign(rapm=rapm["rapm"] - rapm.groupby(["episode", "season"])["rapm"].transform("mean"))
    both = pd.concat([rapm.assign(panel="raw"), centred.assign(panel="recentred to mean 0 per league-season")])
    real_rapm = pd.read_csv(REAL_RAPM).query("season >= @REAL_SEASONS[0] and season <= @REAL_SEASONS[1]")
    save(tube(both, "rapm", "Season RAPM of players who played: simulated vs real", "RAPM (points per 100 poss.)",
              real=real_rapm.rename(columns={"rapm": "value"})),
         "talent", "rapm_tube", width=13, height=5.5)

other = (players.groupby(["episode", "season"])
         .agg(mean_age=("age", "mean"), belief_error_mean=("belief_error", "mean"),
              belief_error_sd=("belief_error", "std"))
         .reset_index().melt(id_vars=["episode", "season"], var_name="stat", value_name="value"))
save(traces(other, "value", "Age and belief error (belief - true theta), all players", "", facet="stat"),
     "talent", "age_and_belief_error", width=12, height=4.5)

# Is there a winner's curse? Belief error by roster status. Status compares a player's team with last season's.
# Rows of retired players are reused by draftees, so a row is the same person only if age went up by exactly 1.
# (A Kalman posterior mean satisfies E[theta | belief] = belief, so selecting on belief alone should not bias it.)
pl = players.sort_values(["episode", "player", "season"])
prev = pl.groupby(["episode", "player"])[["team", "age"]].shift(1)
same = prev["age"].eq(pl["age"] - 1)
pl["status"] = np.select([pl["team"] < 0, ~same, prev["team"].eq(pl["team"])],
                         ["unsigned", "new entrant (drafted)", "stayed with team"], "joined new team")
pl = pl[pl["season"] > 0]   # season 0 has no previous season
err = pl.groupby(["season", "status"])["belief_error"].agg(["mean", "std", "size"]).reset_index()
err["se"] = err["std"] / np.sqrt(err["size"])
p = (ggplot(err, aes("season", "mean", color="status"))
     + geom_hline(yintercept=0, linetype="dashed", color="grey")
     + geom_errorbar(aes(ymin="mean - 1.96*se", ymax="mean + 1.96*se"), width=0.2)
     + geom_line() + geom_point()
     + labs(title="Belief error (belief - true theta) by roster status",
            subtitle=f"> 0: overrated. Status at the first pick of the season.\nsd of the error: "
                     + ", ".join(f"{s} {v:.2f}" for s, v in pl.groupby("status")["belief_error"].std().items()),
            x="Season", y="Mean belief - theta (95% CI)", color="")
     + theme_minimal())
save(p, "talent", "belief_error_by_status", width=10, height=5)

pl["belief_bin"] = np.floor(pl["belief"]) + 0.5
cal = (pl.groupby(["status", "belief_bin"])
       .agg(belief=("belief", "mean"), theta=("rating", "mean"), n=("rating", "size")).reset_index())
cal = cal[cal["n"] >= 200]
p = (ggplot(cal, aes("belief", "theta"))
     + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey")
     + geom_line(color=SIM_COLOR) + geom_point(aes(size="n"), color=SIM_COLOR)
     + facet_wrap("~status")
     + labs(title="Calibration of beliefs: mean true theta per belief bin",
            subtitle="on the dashed line: E[theta | belief] = belief (no selection bias)",
            x="Belief", y="Mean true theta", size="players")
     + theme_minimal())
save(p, "talent", "belief_calibration_by_status", width=10, height=7)

# ===============================================================================================================
# 6. Talent concentration
# ===============================================================================================================
sd_strength = ts.groupby(["episode", "season"])["true_strength"].std().rename("value").reset_index()
save(traces(sd_strength, "value", "Spread of team strength", "sd over teams of true team rating (best lineup)"),
     "talent", "team_strength_sd")

top = (players.sort_values("rating", ascending=False).groupby(["episode", "season"]).head(TOP_N_PLAYERS))
top_counts = top[top["rostered"]].groupby(["episode", "season", "team"]).size()
top_share = (top_counts.groupby(["episode", "season"])
             .apply(lambda c: c.nlargest(TOP_K_TEAMS).sum() / TOP_N_PLAYERS).rename("value").reset_index())
save(traces(top_share, "value", f"Concentration of stars: share of the league's top {TOP_N_PLAYERS} players "
                                f"held by the {TOP_K_TEAMS} teams with most of them",
            "share", real=None) + geom_hline(yintercept=TOP_K_TEAMS / 30, linetype="dotted", color="grey")
     + labs(subtitle=f"thin: episodes; thick: mean; dotted: even spread ({TOP_K_TEAMS}/30)"),
     "talent", "star_concentration", width=9, height=5)

# ===============================================================================================================
# 7. Payroll vs the cap and the tax line
# ===============================================================================================================
ts["over_cap"] = ts["payroll"] > SALARY_CAP
ts["over_tax"] = ts["payroll"] > TAX_LINE
counts = (ts.groupby(["episode", "season"])[["over_cap", "over_tax"]].sum().reset_index()
          .melt(id_vars=["episode", "season"], var_name="threshold", value_name="teams"))
counts["threshold"] = counts["threshold"].map({"over_cap": f"payroll > cap ({SALARY_CAP:.0f})",
                                               "over_tax": f"payroll > tax line ({TAX_LINE:.0f})"})
save(traces(counts, "teams", "Teams above the salary thresholds", "teams (of 30)", facet="threshold"),
     "salary", "teams_over_thresholds", width=11, height=5)

p = (ggplot(ts.assign(season=ts["season"].astype(str)), aes("season", "payroll"))
     + geom_boxplot(fill="#6BAFD6", outlier_alpha=0.1)
     + geom_hline(yintercept=SALARY_CAP, linetype="dashed")
     + geom_hline(yintercept=TAX_LINE, linetype="dashed", color=REAL_COLOR)
     + annotate("text", x=0.6, y=SALARY_CAP + 2, label="cap", ha="left", size=8)
     + annotate("text", x=0.6, y=TAX_LINE + 2, label="tax line", ha="left", size=8, color=REAL_COLOR)
     + labs(title="Payroll by season", x="Season", y="Payroll ($M)")
     + theme_minimal())
save(p, "salary", "payroll_by_season")

ts["payroll_bin"] = (ts["payroll"] // 5) * 5 + 2.5
pw = ts.groupby("payroll_bin")["win_pct"].agg(["mean", "std", "size"]).reset_index()
pw = pw[pw["size"] >= 30]
pw["se"] = pw["std"] / np.sqrt(pw["size"])
p = (ggplot(pw, aes("payroll_bin", "mean"))
     + geom_errorbar(aes(ymin="mean - 1.96*se", ymax="mean + 1.96*se"), width=1, color=SIM_COLOR)
     + geom_line(color=SIM_COLOR) + geom_point(aes(size="size"), color=SIM_COLOR)
     + labs(title="Does payroll buy wins?", subtitle="mean win% per $5M payroll bin (95% CI); bins with n >= 30",
            x="Payroll ($M)", y="Win %", size="team-seasons")
     + theme_minimal())
save(p, "salary", "payroll_vs_winpct")

summary = pd.DataFrame({
    "share_team_seasons_over_cap": [ts["over_cap"].mean()],
    "share_team_seasons_over_tax": [ts["over_tax"].mean()],
    "mean_teams_over_cap_per_season": [ts.groupby(["episode", "season"])["over_cap"].sum().mean()],
    "mean_teams_over_tax_per_season": [ts.groupby(["episode", "season"])["over_tax"].sum().mean()],
    "mean_payroll": [ts["payroll"].mean()],
    "max_payroll": [ts["payroll"].max()],
    "mean_tax_penalty_reward_units": [ts["tax_penalty"].mean()],
})
(OUT / "salary").mkdir(parents=True, exist_ok=True)
summary.to_csv(OUT / "salary" / "salary_summary.csv", index=False)
print("\nSalary summary:\n" + summary.T.to_string(header=False))
print(f"\nSaved plots to {OUT}")
