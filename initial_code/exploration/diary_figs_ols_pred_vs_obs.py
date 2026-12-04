#%%
# Diary figures (PDF, dated file names, saved to project_diary/figs):
#   predicted vs observed next-season RAPM, strictly out-of-sample (expanding window by season), for
#     - OLS lag 1 + age + age^2 (the original AR(1)-style model)    on our RAPM and on DARKO WOWY RAPM
#     - the same OLS + possessions                                   on our RAPM and on DARKO WOWY RAPM
#     - the state-space model                                        on our RAPM and on DARKO WOWY RAPM
#   plus the three-seasons-ahead attenuation plot (best OLS vs state-space, our RAPM).
# "Possessions" = log(next-season possessions) and its interaction with last season's RAPM.
# DARKO caveats: its ratings are smoothed across seasons (incl. the future), so its predictability is inflated;
#   the state-space model on DARKO is misspecified (it assumes independent single-season measurements) and,
#   with no draft year in the DARKO table, rookies are flagged by first appearance after 2006-07.
# Plot style follows the predicted-vs-actual plot in models/next_season_rapm.py.
# Reuses models/state_space_rating.py (its relative paths "../data", "../results" also resolve from here).
import contextlib
import io
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from plotnine import *

FIG_DIR = Path("../../project_diary/figs")
TODAY = date.today().isoformat()
MIN_TRAIN = 3
F_LAG = "rapm_next ~ rapm_lag + I(age_next - 27) + I((age_next - 27)**2)"
F_POSS = F_LAG + " + lp + rapm_lag:lp"

# ---------- state-space code ----------
src = open("../models/state_space_rating.py").read().split("#%%")
cell = lambda key: next(c for c in src if key in c)
ns = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src[1], ns)                                   # loads our RAPM panel into ns["df"], ns["D"]
    ns["main"] = ns["fit"](ns["D"], se=False)
    ns["P_"] = ns["main"]["p"]
    exec(cell("4. OUT-OF-SAMPLE"), ns)                 # ns["oof"]: out-of-sample rows incl. "State-space"
    exec(cell("9. VISUAL COMPARISON"), ns)             # ns["att"]: attenuation table


# ---------- data: pairs (season t -> t+1) ----------
def own_pairs():
    df = ns["df"]
    cur = df[["player_id", "t", "rapm"]].rename(columns={"rapm": "rapm_lag"})
    nxt = df[["player_id", "t", "rapm", "age", "possessions"]].assign(t=df["t"] - 1).rename(
        columns={"rapm": "rapm_next", "age": "age_next", "possessions": "poss_next"})
    return cur.merge(nxt, on=["player_id", "t"]).rename(columns={"t": "tidx"})


def darko_entries():
    e = pd.read_csv("../data/processed/all_rapm_entries.csv")
    return e[~e.duplicated(["Player", "season"], keep=False)]          # drop name collisions


def darko_pairs():
    """The original lag table (lagged_ratings.csv), plus next-season possessions from the DARKO entries."""
    lag = pd.read_csv("../data/processed/lagged_ratings.csv")
    lag["age_next"] = pd.to_numeric(lag["age_next"], errors="coerce")
    e = darko_entries()[["Player", "season", "Possessions"]].rename(
        columns={"Player": "player", "season": "season_afterwards", "Possessions": "poss_next"})
    lag = lag.merge(e, on=["player", "season_afterwards"]).dropna(subset=["age_next", "poss_next"])
    seasons = sorted(lag["season"].unique())
    return lag.assign(tidx=lag["season"].map({s: i for i, s in enumerate(seasons)}))


def oos_ols(pairs, formula):
    pairs = pairs.assign(lp=np.log(pairs["poss_next"]))
    rows = []
    for t in range(MIN_TRAIN - 1, pairs["tidx"].max() + 1):
        train, test = pairs[pairs["tidx"] < t], pairs[pairs["tidx"] == t]
        fit = smf.ols(formula, data=train).fit()
        rows.append(pd.DataFrame({"actual": test["rapm_next"].to_numpy(), "pred": fit.predict(test).to_numpy(),
                                  "train_mean": train["rapm_next"].mean()}))
    return pd.concat(rows, ignore_index=True)


def oos_state_space(df_panel):
    """Expanding window: fit on seasons <= t, one-step forecast for players observed in t and t+1."""
    seasons = sorted(df_panel["season"].unique())
    D = ns["make_arrays"](df_panel, len(seasons))
    rows = []
    for t in range(MIN_TRAIN - 1, D["T"] - 1):
        Dt = {**D, "y": np.where(np.arange(D["T"])[:, None] <= t, D["y"], np.nan)}
        p = ns["fit"](Dt, se=False)["p"]
        Dt1 = {**Dt, "y": np.where(np.arange(D["T"])[:, None] <= t + 1, D["y"], np.nan)}
        _, inn = ns["kalman"](p, Dt1, keep=True)
        f = inn[inn["t"] == t + 1]
        f = f[~np.isnan(D["y"][t, f["i"]])]                       # players observed in t and t+1 (consecutive pairs)
        y_train = D["y"][: t + 1][~np.isnan(D["y"][: t + 1])]
        rows.append(pd.DataFrame({"actual": f["y"].to_numpy(), "pred": f["pred_y"].to_numpy(),
                                  "train_mean": y_train.mean()}))
    return pd.concat(rows, ignore_index=True)


def darko_panel():
    e = darko_entries()
    seasons = sorted(e["season"].unique())
    return pd.DataFrame({"player_id": e["Player"].astype("category").cat.codes.to_numpy(), "season": e["season"],
                         "t": e["season"].map({s: i for i, s in enumerate(seasons)}), "rapm": e["WOWY RAPM"],
                         "possessions": e["Possessions"].clip(lower=1.0), "age": e["AGE"],
                         "draft_year": np.nan,                         # not available -> first-appearance rookie rule
                         "draft_position": pd.to_numeric(e["DRAFT_NUMBER"], errors="coerce").fillna(61)}).dropna(subset=["age"])


# ---------- plot ----------
def pv_plot(oof, title, key):
    oof = oof.copy()
    oof["resid"] = oof["actual"] - oof["pred"]
    rmse = np.sqrt((oof["resid"] ** 2).mean())
    r2 = 1 - (oof["resid"] ** 2).sum() / ((oof["actual"] - oof["train_mean"]) ** 2).sum()
    slope = np.polyfit(oof["pred"], oof["actual"], 1)[0]
    oof["vs_line"] = np.where(oof["resid"] > 0, "Above line (under-predicted)", "Below line (over-predicted)")
    lim = (min(oof["pred"].min(), oof["actual"].min()) - 0.5, max(oof["pred"].max(), oof["actual"].max()) + 0.5)
    p = (ggplot(oof, aes("pred", "actual", color="vs_line"))
         + geom_point(alpha=0.35, size=1.5)
         + geom_abline(slope=1, intercept=0, color="black")
         + geom_smooth(aes(group=1), method="lm", color="blue", linetype="dashed", se=False)
         + scale_color_manual(values={"Above line (under-predicted)": "#d95f02",
                                      "Below line (over-predicted)": "#1b9e77"})
         + coord_equal(xlim=lim, ylim=lim)
         + labs(x="Predicted RAPM (next season)", y="Observed RAPM (next season)", color="", title=title,
                subtitle=f"Out-of-sample (expanding window), n = {len(oof)}\n"
                         f"RMSE {rmse:.2f}, R² {r2:.3f}, fitted slope {slope:.2f}\n"
                         f"Black: y = x; blue dashed: fitted line")
         + theme_bw() + theme(legend_position="bottom", figure_size=(7, 7.5)))
    out = FIG_DIR / f"pred_vs_obs_{key}_{TODAY}.pdf"
    p.save(out, verbose=False)
    print(f"{title:55s} n={len(oof):5d} RMSE={rmse:.3f} R2={r2:.3f} slope={slope:.3f} -> {out.name}")


#%%
own, darko = own_pairs(), darko_pairs()
ss_own = ns["oof"][ns["oof"]["model"] == "State-space"][["actual", "pred", "train_mean"]]
with contextlib.redirect_stdout(io.StringIO()):
    ss_darko = oos_state_space(darko_panel())

pv_plot(oos_ols(own, F_LAG), "OLS: lag 1 + age + age² (our RAPM)", "lag1_age")
pv_plot(oos_ols(own, F_POSS), "OLS: lag 1 + age + age² + possessions (our RAPM)", "lag1_age_poss")
pv_plot(ss_own, "State-space model (our RAPM)", "state_space")
pv_plot(oos_ols(darko, F_LAG), "OLS: lag 1 + age + age² (DARKO WOWY RAPM)", "lag1_age_darko")
pv_plot(oos_ols(darko, F_POSS), "OLS: lag 1 + age + age² + possessions (DARKO WOWY RAPM)", "lag1_age_poss_darko")
pv_plot(ss_darko, "State-space model (DARKO WOWY RAPM; misspecified)", "state_space_darko")

#%%
# Attenuation, three seasons ahead (same as results/state_space_calibration/ols_vs_state_space/8_attenuation_3_ahead.png)
att = ns["att"]
p = (ggplot(att, aes("decile", "value", color="what"))
     + geom_line(size=1) + geom_point(size=2.5)
     + scale_color_manual(values={**ns["MODEL_COL"], "Observed": ns["OBS_C"]})
     + scale_x_continuous(breaks=list(range(1, 11)))
     + labs(x="Decile of RAPM in season t (1 = worst, 10 = best)", y="Mean RAPM in season t+3", color="",
            title="Attenuation: three seasons ahead, simulated forward from season t",
            subtitle=f"{len(ns['starts3'])} starts with seasons t..t+3 observed; 100 simulations per start")
     + theme_bw() + theme(figure_size=(9, 5.5), legend_position="bottom"))
out = FIG_DIR / f"attenuation_3_ahead_ols_vs_state_space_{TODAY}.pdf"
p.save(out, verbose=False)
print("Attenuation figure ->", out.name)


#%%
# ---------- Multi-season simulation: attenuation (3 seasons ahead) and SD ratio (1-5 seasons ahead) ----------
# Each model is fitted on all data of its dataset and iterated forward on its own draws from a player's RAPM in
# season t, using actual ages and possessions (needed by the possessions OLS and the state-space measurement).
# Starts: player-seasons with seasons t..t+h all observed. 100 simulations per start.
# SD ratio = SD of simulated values / SD of observed values at that horizon (below 1 = compressed distribution).
OLS_A, OLS_B, SS = "OLS lag 1 + age + age²", "OLS lag 1 + age + age² + possessions", "State-space"
MCOL = {OLS_A: "#00b894", OLS_B: "#f47230", SS: "#257de0", "Observed": "#191919"}
H_MAX, R_SIM = 5, 100
rng = np.random.default_rng(42)


def prepare(panel, pairs_fit):
    seasons = sorted(panel["season"].unique())
    D = ns["make_arrays"](panel, len(seasons))
    p_ss = ns["fit"](D, se=False)["p"]
    _, inn = ns["kalman"](p_ss, D, keep=True)
    pf = pairs_fit.assign(lp=np.log(pairs_fit["poss_next"]))
    return {"p": p_ss,
            "filt": {(D["players"][i], t): (m, v) for t, i, m, v in inn[["t", "i", "filt_theta", "filt_var"]].itertuples(index=False)},
            "obs": {(p, t): (r, a, ps) for p, t, r, a, ps in panel[["player_id", "t", "rapm", "age", "possessions"]].itertuples(index=False)},
            "ols": {OLS_A: smf.ols(F_LAG, data=pf).fit(), OLS_B: smf.ols(F_POSS, data=pf).fit()}}


def simulate_ahead(ds, h):
    obs = ds["obs"]
    starts = [(p, t) for (p, t) in obs if all((p, t + s) in obs for s in range(1, h + 1))]
    start = np.array([obs[k][0] for k in starts])
    age = np.array([[obs[(p, t + s)][1] for s in range(1, h + 1)] for p, t in starts])
    poss = np.array([[obs[(p, t + s)][2] for s in range(1, h + 1)] for p, t in starts])
    actual = np.array([obs[(p, t + h)][0] for p, t in starts])
    out, paths = {}, {}
    for name, m in ds["ols"].items():
        paths[name] = np.empty((len(starts), h))
        lag = np.repeat(start[None, :], R_SIM, 0)
        for s in range(h):
            X = pd.DataFrame({"rapm_lag": lag.ravel(), "age_next": np.tile(age[:, s], R_SIM),
                              "lp": np.tile(np.log(poss[:, s]), R_SIM)})
            lag = m.predict(X).to_numpy().reshape(R_SIM, -1) + rng.normal(0, np.sqrt(m.scale), lag.shape)
            paths[name][:, s] = lag.mean(0)
        out[name] = lag
    p = ds["p"]
    m0 = np.array([ds["filt"][k][0] for k in starts]); v0 = np.array([ds["filt"][k][1] for k in starts])
    th = m0[None, :] + np.sqrt(v0)[None, :] * rng.standard_normal((R_SIM, len(starts)))
    paths[SS] = np.empty((len(starts), h))
    for s in range(h):
        th = p["c"] + p["rho"] * th + ns["age_drift"](p, age[:, s])[None, :] + rng.normal(0, np.sqrt(p["tau2"]), th.shape)
        sf = poss[:, s] / (poss[:, s] + p["k"])
        y_s = sf * th + sf * rng.standard_normal(th.shape) * np.sqrt(p["sigma2"] / poss[:, s])
        paths[SS][:, s] = y_s.mean(0)
    out[SS] = y_s
    actual_path = np.array([[obs[(p_, t + s_)][0] for s_ in range(1, h + 1)] for p_, t in starts])
    return start, actual, out, paths, actual_path


DATASETS = {"Our single-season RAPM": prepare(ns["df"], own),
            "DARKO WOWY RAPM": prepare(darko_panel(), darko.rename(columns={"player": "player_id"}))}

att_rows, sd_rows, err_rows = [], [], []
for dname, ds in DATASETS.items():
    for h in range(1, H_MAX + 1):
        start, actual, sims, _, _ = simulate_ahead(ds, h)
        for name, dr in sims.items():
            sd_rows.append({"data": dname, "h": h, "model": name, "sd_ratio": dr.std() / actual.std(), "n": len(actual)})
        if h == 3:
            dec = pd.qcut(start, 10, labels=False)
            att_rows.append(pd.DataFrame({"data": dname, "decile": np.arange(1, 11), "model": "Observed",
                                          "value": pd.Series(actual).groupby(dec).mean().to_numpy()}))
            for name, dr in sims.items():
                e_ = pd.Series(actual - dr.mean(0)).groupby(dec)
                err_rows.append(pd.DataFrame({"data": dname, "decile": np.arange(1, 11), "model": name,
                                              "Signed error (observed − predicted)": e_.mean().to_numpy(),
                                              "RMSE": np.sqrt(e_.apply(lambda x: (x ** 2).mean())).to_numpy()}))
                att_rows.append(pd.DataFrame({"data": dname, "decile": np.arange(1, 11), "model": name,
                                              "value": pd.Series(dr.mean(0)).groupby(dec).mean().to_numpy()}))
att_all, sd_all = pd.concat(att_rows), pd.DataFrame(sd_rows)
for d_ in (att_all, sd_all):
    d_["data"] = pd.Categorical(d_["data"], list(DATASETS))
print(sd_all.pivot_table(index=["data", "h"], columns="model", values="sd_ratio", observed=True).round(3).to_string())
print(att_all[att_all["decile"].isin([1, 10])].pivot_table(index=["data", "decile"], columns="model", values="value",
                                                           observed=True).round(2).to_string())

for version, models in [("ols_only", [OLS_A, OLS_B]), ("all_models", [OLS_A, OLS_B, SS])]:
    a = att_all[att_all["model"].isin(models + ["Observed"])]
    (ggplot(a, aes("decile", "value", color="model"))
     + geom_line(size=1) + geom_point(size=2.3)
     + scale_color_manual(values=MCOL, breaks=models + ["Observed"])
     + scale_x_continuous(breaks=list(range(1, 11))) + facet_wrap("data")
     + labs(x="Decile of RAPM in season t (1 = worst, 10 = best)", y="Mean RAPM in season t+3", color="",
            title="Attenuation: three seasons ahead, simulated forward from season t",
            subtitle="Each model iterated on its own draws; 100 simulations per start")
     + theme_bw() + theme(figure_size=(12, 5.5), legend_position="bottom")
     ).save(FIG_DIR / f"attenuation_3_ahead_{version}_{TODAY}.pdf", verbose=False)

    s_ = sd_all[sd_all["model"].isin(models)]
    (ggplot(s_, aes("h", "sd_ratio", color="model"))
     + geom_hline(yintercept=1, linetype="dashed", color="#191919")
     + geom_line(size=1) + geom_point(size=2.3)
     + scale_color_manual(values=MCOL, breaks=models) + facet_wrap("data")
     + labs(x="Seasons ahead", y="SD of simulated / SD of observed", color="",
            title="Spread of simulated RAPM relative to observed (1 = same spread, below 1 = compressed)",
            subtitle="Each model iterated on its own draws from season t; observed = actual RAPM at that horizon")
     + theme_bw() + theme(figure_size=(12, 5.5), legend_position="bottom")
     ).save(FIG_DIR / f"sd_ratio_by_horizon_{version}_{TODAY}.pdf", verbose=False)
print("Saved attenuation and SD-ratio PDFs (ols_only, all_models)")


#%%
# ---------- Error by decile of RAPM at t, three seasons ahead ----------
err_all = pd.concat(err_rows).melt(id_vars=["data", "decile", "model"], var_name="metric", value_name="value")
err_all["data"] = pd.Categorical(err_all["data"], list(DATASETS))
err_all["metric"] = pd.Categorical(err_all["metric"], ["Signed error (observed − predicted)", "RMSE"])
print(pd.concat(err_rows).set_index(["data", "model", "decile"]).round(2).unstack("decile").iloc[:, [0, 9, 10, 19]].to_string())

# ---------- Star trajectories: top 10% at season t, followed 4 seasons ----------
# Fixed sample: starts with seasons t..t+4 all observed; the same players for observed and simulated paths,
# so survivorship (who stays in the league 4 more seasons) is identical for every line.
H_TRAJ = 4
traj_rows = []
for dname, ds in DATASETS.items():
    start, _, _, paths, actual_path = simulate_ahead(ds, H_TRAJ)
    top = start >= np.quantile(start, 0.9)
    traj_rows.append(pd.DataFrame({"data": dname, "model": "Observed", "step": np.arange(H_TRAJ + 1),
                                   "value": np.r_[start[top].mean(), actual_path[top].mean(0)], "n": top.sum()}))
    for name, pth in paths.items():
        traj_rows.append(pd.DataFrame({"data": dname, "model": name, "step": np.arange(H_TRAJ + 1),
                                       "value": np.r_[start[top].mean(), pth[top].mean(0)], "n": top.sum()}))
traj = pd.concat(traj_rows)
traj["data"] = pd.Categorical(traj["data"], list(DATASETS))
print(traj.pivot_table(index=["data", "model"], columns="step", values="value", observed=True).round(2).to_string())
n_txt = ", ".join(f"{d}: {int(traj[traj['data'] == d]['n'].iloc[0])} player-seasons" for d in DATASETS)

for version, models in [("ols_only", [OLS_A, OLS_B]), ("all_models", [OLS_A, OLS_B, SS])]:
    t_ = traj[traj["model"].isin(models + ["Observed"])]
    (ggplot(t_, aes("step", "value", color="model"))
     + geom_line(size=1) + geom_point(size=2.3)
     + scale_color_manual(values=MCOL, breaks=models + ["Observed"]) + facet_wrap("data")
     + labs(x="Seasons after season t", y="Mean RAPM of the group", color="",
            title="Stars over time: players in the top 10% of RAPM in season t",
            subtitle=f"Players observed in all of seasons t..t+{H_TRAJ}; models simulated from the same season-t values\n"
                     f"{n_txt}")
     + theme_bw() + theme(figure_size=(12, 5.5), legend_position="bottom")
     ).save(FIG_DIR / f"star_trajectory_{version}_{TODAY}.pdf", verbose=False)

    e_ = err_all[err_all["model"].isin(models)]
    (ggplot(e_, aes("decile", "value", color="model"))
     + geom_hline(data=pd.DataFrame({"metric": pd.Categorical(["Signed error (observed − predicted)"],
                                                                  err_all["metric"].cat.categories), "y": [0.0]}),
                  mapping=aes(yintercept="y"), linetype="dashed", color="#191919")
     + geom_line(size=1) + geom_point(size=2.3)
     + scale_color_manual(values=MCOL, breaks=models)
     + scale_x_continuous(breaks=list(range(1, 11)))
     + facet_grid("metric ~ data", scales="free_y")
     + labs(x="Decile of RAPM in season t (1 = worst, 10 = best)", y="", color="",
            title="Error three seasons ahead, by starting level",
            subtitle="Signed error > 0: the model predicts too low (too pessimistic)")
     + theme_bw() + theme(figure_size=(12, 7.5), legend_position="bottom")
     ).save(FIG_DIR / f"error_by_decile_3_ahead_{version}_{TODAY}.pdf", verbose=False)
print("Saved star-trajectory and error-by-decile PDFs (ols_only, all_models)")


#%%
# ---------- Single-panel versions on our RAPM only (for a combined three-panel figure in the diary) ----------
# (a) star trajectory, (b) attenuation by decile, (c) SD ratio by horizon. All three models + observed.
OWN = "Our single-season RAPM"
ALL3 = [OLS_A, OLS_B, SS]
SMALL = theme_bw() + theme(figure_size=(6, 4.6), legend_position="bottom", legend_direction="vertical",
                           plot_title=element_text(size=11))

t_ = traj[(traj["data"] == OWN) & traj["model"].isin(ALL3 + ["Observed"])]
(ggplot(t_, aes("step", "value", color="model")) + geom_line(size=1) + geom_point(size=2.3)
 + scale_color_manual(values=MCOL, breaks=ALL3 + ["Observed"])
 + labs(x="Seasons after season t", y="Mean RAPM", color="", title="(a) Top 10% in season t, followed forward")
 + SMALL).save(FIG_DIR / f"panel_a_star_trajectory_ownrapm_{TODAY}.pdf", verbose=False)

a_ = att_all[(att_all["data"] == OWN) & att_all["model"].isin(ALL3 + ["Observed"])]
(ggplot(a_, aes("decile", "value", color="model")) + geom_line(size=1) + geom_point(size=2.3)
 + scale_color_manual(values=MCOL, breaks=ALL3 + ["Observed"]) + scale_x_continuous(breaks=list(range(1, 11)))
 + labs(x="Decile of RAPM in season t", y="Mean RAPM in season t+3", color="", title="(b) Three seasons ahead, by starting decile")
 + SMALL).save(FIG_DIR / f"panel_b_attenuation_ownrapm_{TODAY}.pdf", verbose=False)

s_ = sd_all[(sd_all["data"] == OWN) & sd_all["model"].isin(ALL3)]
(ggplot(s_, aes("h", "sd_ratio", color="model")) + geom_hline(yintercept=1, linetype="dashed", color="#191919")
 + geom_line(size=1) + geom_point(size=2.3) + scale_color_manual(values=MCOL, breaks=ALL3)
 + labs(x="Seasons ahead", y="SD simulated / SD observed", color="", title="(c) Spread of simulated RAPM")
 + SMALL).save(FIG_DIR / f"panel_c_sd_ratio_ownrapm_{TODAY}.pdf", verbose=False)
print("Saved single-panel (a)(b)(c) PDFs on our RAPM")
