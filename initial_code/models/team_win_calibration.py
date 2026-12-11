"""Calibration of the rating system against real team wins, 2006-07..2017-18.

Team rating = minute-weighted mean theta of the players who actually played for the team that season
    r = sum_i share_i * theta_i,   share_i = player i's minutes for the team / team's total minutes (sums to 1),
the same form as the environment's team rating (lineup weights summing to 1, dotted with talent).
Expected wins use the environment's game model unchanged (free_agency/season_sim.play_season):
    P(A beats B) = logistic(r_A - r_B), no home court, no free parameter,
summed over each team's real schedule, and compared with its actual regular-season wins.

Two theta versions (theta_filtered.csv, model C):
  theta_pred  belief ENTERING the season (RAPM up to last season): an honest out-of-sample forecast.
              2006-07 is excluded: there theta_pred is the entry prior only, with no information.
  theta_filt  belief AFTER the season (includes this season's RAPM): in-sample. RAPM is a regression of these very
              games' point margins on the players, so this fits partly by construction; it is the closest thing to
              the true theta the environment plays its games with.
Diagnostic, not used by the environment: the game-level logit slope beta in P = logistic(beta * (r_A - r_B)) [+ home],
i.e. the scale the data would choose (the environment fixes beta = 1, no home term).
Noise floor: even exact ratings leave binomial noise, SD = sqrt(sum p(1-p)) per team-season (about 4.3 wins).

Run from initial_code/models: python team_win_calibration.py  -> results/team_win_calibration/
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/team_win_calibration"
OUT.mkdir(parents=True, exist_ok=True)

# Minutes by (game, team, player); win/home flag per player-game from PlayerStatistics (joined on ids, so team
# renames/relocations do not matter).
m = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "data/raw/season_minute_files/*.parquet")))])
ps = pd.read_csv(ROOT / "data/raw/PlayerStatistics.csv", usecols=["personId", "gameId", "win", "home"])
ps = ps.drop_duplicates(["personId", "gameId"])
m["gid"] = m.game_id.astype(int)
m = m.merge(ps, left_on=["player_id", "gid"], right_on=["personId", "gameId"], how="left")
print(f"player-game rows without a win flag: {m.win.isna().sum()} of {len(m)}")   # one matched player per team-game suffices

games = m.groupby(["season", "game_id", "team"]).agg(win=("win", "max"), home=("home", "max")).reset_index()
assert games.win.notna().all()
assert (games.groupby("game_id").size() == 2).all() and (games.groupby("game_id").win.sum() == 1).all()
opp = games[["game_id", "team"]].rename(columns={"team": "opp"})
games = games.merge(opp, on="game_id").query("team != opp")

theta = pd.read_csv(ROOT / "data/processed/theta_filtered.csv")[["player_id", "season", "theta_pred", "theta_filt"]]
pm = m.groupby(["season", "team", "player_id"]).minutes.sum().reset_index()
pm = pm.merge(theta[["player_id", "season"]], on=["player_id", "season"])   # drops 33 player-seasons with < 5 s played
pm["share"] = pm.minutes / pm.groupby(["season", "team"]).minutes.transform("sum")
pm = pm.merge(theta, on=["player_id", "season"], how="left")
assert pm[["theta_pred", "theta_filt"]].notna().all().all()

rows, fig_data = [], {}
for th in ["theta_pred", "theta_filt"]:
    r = pm.assign(x=pm.share * pm[th]).groupby(["season", "team"]).x.sum().rename("r")
    g = games.join(r, on=["season", "team"]).join(r.rename("r_opp"), on=["season", "opp"])
    if th == "theta_pred":
        g = g[g.season != "2006-07"]
    g["diff"] = g.r - g.r_opp
    g["p_env"] = 1 / (1 + np.exp(-g["diff"]))

    # The scale the data would choose (diagnostic): game-level logit, each game once (home team's row).
    h = g[g.home == 1]
    b1 = sm.Logit(h.win, h[["diff"]]).fit(disp=0)
    b2 = sm.Logit(h.win, sm.add_constant(h[["diff"]])).fit(disp=0)
    g["p_fit"] = 1 / (1 + np.exp(-b1.params["diff"] * g["diff"]))

    ts = g.groupby(["season", "team"]).agg(wins=("win", "sum"), env=("p_env", "sum"), fit=("p_fit", "sum"),
                                           r=("r", "first"), var=("p_env", lambda p: (p * (1 - p)).sum()))
    ols = sm.OLS(ts.wins, sm.add_constant(ts.env)).fit()
    rmse = lambda pred: float(np.sqrt(((ts.wins - pred) ** 2).mean()))
    rows.append({"theta": th, "team_seasons": len(ts), "corr": ts.wins.corr(ts.env), "rmse_env": rmse(ts.env),
                 "calib_slope": ols.params["env"], "calib_slope_se": ols.bse["env"], "calib_intercept": ols.params["const"],
                 "sd_pred_wins": ts.env.std(), "sd_actual_wins": ts.wins.std(), "rmse_fitted_beta": rmse(ts.fit),
                 "beta": b1.params["diff"], "beta_se": b1.bse["diff"], "beta_with_home": b2.params["diff"],
                 "home_logit": b2.params["const"], "binomial_noise_floor": float(np.sqrt(ts["var"].mean())),
                 "sd_team_rating": ts.r.std()})
    fig_data[th] = ts
    ts.to_csv(OUT / f"team_seasons_{th}.csv")

res = pd.DataFrame(rows).set_index("theta").T
res.to_csv(OUT / "calibration_summary.csv")
pd.set_option("display.float_format", "{:.3f}".format)
print(res.to_string())

# Benchmark for the out-of-sample version: last season's wins (persistence)
w = fig_data["theta_filt"].wins.unstack("season")
seasons = list(w.columns)
naive = pd.concat([pd.DataFrame({"wins": w[s], "last": w[p]}) for p, s in zip(seasons[:-1], seasons[1:])]).dropna()
print(f"\nbenchmark, last season's wins (2007-08 on): corr {naive.wins.corr(naive['last']):.3f}, "
      f"RMSE {np.sqrt(((naive.wins - naive['last']) ** 2).mean()):.2f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
titles = {"theta_pred": "Belief entering the season (out of sample)", "theta_filt": "Belief after the season (in sample)"}
for ax, (th, ts) in zip(axes, fig_data.items()):
    ax.plot([0, 82], [0, 82], color="#9a9a9a", lw=1, zorder=1)
    ax.scatter(ts.env, ts.wins, s=14, color="#2a6fbb", alpha=0.6, edgecolor="white", linewidth=0.5, zorder=2)
    rr = res[th]
    ax.set_title(titles[th], fontsize=10)
    ax.text(0.03, 0.97, f"corr {rr['corr']:.2f}\nRMSE {rr['rmse_env']:.1f} wins\nslope {rr['calib_slope']:.2f}",
            transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xlabel("Expected wins, environment game model")
    ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Actual wins")
axes[0].set_xlim(0, 82); axes[0].set_ylim(0, 82)
fig.suptitle("Team wins vs minute-weighted theta, 2006-07 to 2017-18 (grey: 45° line)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "wins_calibration.png", dpi=150); fig.savefig(OUT / "wins_calibration.pdf")
print(f"written {OUT}")
