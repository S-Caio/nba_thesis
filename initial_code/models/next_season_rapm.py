#%%
# Next-season RAPM model: E[rapm_next | rapm_lag, age_next, draft_position] + Normal noise.
# Evaluates it (temporal CV, posterior predictive check), then fits on all data and saves it.
# Reads lagged_ratings.csv (built by processing/build_rapm_tables.py).
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from plotnine import *

from free_agency.useful_objects.rapm_model import NextSeasonRAPMModel

# Undrafted / missing draft position -> 61, age as float (same cleaning the simulation uses)
lag_df = NextSeasonRAPMModel._clean(pd.read_csv("../data/processed/lagged_ratings.csv"))


model = smf.ols("rapm_next ~ rapm_lag + I(age_next - 27) + I((age_next - 27)**2)"
                " + I(draft_position - 30) + I((draft_position - 30)**2)", data=lag_df)
mdf = model.fit(cov_type="cluster", cov_kwds={"groups": lag_df["player"]})

print(mdf.summary())

#%%
# Only plot ages with enough data
age_counts = lag_df["age_next"].value_counts()
AGE_RANGES = np.array([a for a in range(19, 42) if age_counts.get(a, 0) >= 30])

new = pd.DataFrame({"rapm_lag": 0.0,
                    "age_next": AGE_RANGES,
                    "draft_position": 15})
pred = mdf.get_prediction(new).summary_frame(alpha=0.05)
plot_df = pd.DataFrame({"age": AGE_RANGES,
                        "fit": pred["mean"].values,
                        "lo": pred["mean_ci_lower"].values,
                        "hi": pred["mean_ci_upper"].values})

(ggplot(plot_df, aes("age", "fit"))
 + geom_ribbon(aes(ymin="lo", ymax="hi"), alpha=0.2)
 + geom_line()
 + labs(x="Age in predicted season", y="Expected RAPM",
        title="Age curve (previous RAPM = 0, draft pick 15)")
 + theme_bw()).show()

#%%
MIN_TRAIN_SEASONS = 3
FORMULA = ("rapm_next ~ rapm_lag + I(age_next - 27) + I((age_next - 27)**2)"
           " + I(draft_position - 30) + I((draft_position - 30)**2)")

cv = lag_df.dropna(subset=["rapm_next", "rapm_lag", "age_next", "draft_position"]).copy()
cv["age_next"] = cv["age_next"].astype(float)
seasons_cv = sorted(cv["season"].unique())          # "2007-08" strings sort chronologically
print("Seasons available:", seasons_cv)

# ---------- EXPANDING-WINDOW TEMPORAL CV ----------
rows = []
for i in range(MIN_TRAIN_SEASONS, len(seasons_cv)):
    test_season = seasons_cv[i]
    train = cv[cv["season"].isin(seasons_cv[:i])]
    test = cv[cv["season"] == test_season]

    full = smf.ols(FORMULA, data=train).fit()
    lag_only = smf.ols("rapm_next ~ rapm_lag", data=train).fit()

    preds = {
        "OLS (lag + age + draft)": full.predict(test).to_numpy(),
        "OLS (lag only)":          lag_only.predict(test).to_numpy(),
        "Persistence (next = lag)": test["rapm_lag"].to_numpy(),
        "Training mean":           np.full(len(test), train["rapm_next"].mean()),
    }
    for name, p in preds.items():
        rows.append(pd.DataFrame({
            "fold": test_season, "model": name, "player": test["player"].to_numpy(),
            "age": test["age_next"].to_numpy(), "rapm_lag": test["rapm_lag"].to_numpy(),
            "actual": test["rapm_next"].to_numpy(), "pred": p,
            "train_mean": train["rapm_next"].mean(),
        }))

oof = pd.concat(rows, ignore_index=True)
oof["resid"] = oof["actual"] - oof["pred"]          # >0: model under-predicted

# ---------- ERROR METRICS ----------
def metrics(g):
    sse = (g["resid"] ** 2).sum()
    sst = ((g["actual"] - g["train_mean"]) ** 2).sum()   # vs the training-mean forecast
    slope = np.polyfit(g["pred"], g["actual"], 1)[0] if g["pred"].std() > 0 else np.nan
    return pd.Series({
        "n": len(g),
        "RMSE": np.sqrt(sse / len(g)),
        "MAE": g["resid"].abs().mean(),
        "bias": g["resid"].mean(),
        "R2_oos": 1 - sse / sst,
        "calib_slope": slope,       # 1 = well calibrated; <1 = predictions too spread out
    })

pooled = oof.groupby("model").apply(metrics).reset_index()
by_fold = oof.groupby(["model", "fold"]).apply(metrics).reset_index()
print("POOLED out-of-fold:");  print(pooled.round(3).to_string(index=False))
print("\nRMSE by fold:")
print(by_fold.pivot(index="fold", columns="model", values="RMSE").round(3))

# ---------- PRED vs ACTUAL ----------
main = oof[oof["model"] == "OLS (lag + age + draft)"].copy()
main["vs_line"] = np.where(main["resid"] > 0, "Above line (under-predicted)",
                           "Below line (over-predicted)")
lim = (min(main["pred"].min(), main["actual"].min()) - 0.5,
       max(main["pred"].max(), main["actual"].max()) + 0.5)

(ggplot(main, aes("pred", "actual", color="vs_line"))
 + geom_point(alpha=0.35, size=1.5)
 + geom_abline(slope=1, intercept=0, color="black")
 + geom_smooth(aes(group=1), method="lm", color="blue", linetype="dashed", se=False)
 + scale_color_manual(values={"Above line (under-predicted)": "#d95f02",
                              "Below line (over-predicted)": "#1b9e77"})
 + coord_equal(xlim=lim, ylim=lim)
 + labs(x="Predicted RAPM", y="Actual RAPM", color="",
        title="Temporal CV: predicted vs actual (black = y = x, blue = fitted slope)")
 + theme_bw()).show()

# ---------- DIAGNOSTICS ----------
# 1. Binned calibration: mean actual vs mean predicted, by prediction decile
main["bin"] = pd.qcut(main["pred"], 10, duplicates="drop")
cal = (main.groupby("bin", observed=True)
           .agg(pred=("pred", "mean"), actual=("actual", "mean"),
                se=("actual", lambda x: x.std() / np.sqrt(len(x)))).reset_index())
(ggplot(cal, aes("pred", "actual"))
 + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey")
 + geom_errorbar(aes(ymin="actual - 1.96*se", ymax="actual + 1.96*se"), width=0.05)
 + geom_point() + geom_line()
 + labs(x="Mean predicted (decile)", y="Mean actual", title="Binned calibration")
 + theme_bw()).show()

# 2. Residuals by age (does the model fail at young or old ages?)
age_res = (main.assign(age_bin=main["age"].clip(19, 38).round())
               .groupby("age_bin").agg(bias=("resid", "mean"), n=("resid", "size"),
                                       se=("resid", lambda x: x.std() / np.sqrt(len(x))))
               .reset_index())
(ggplot(age_res, aes("age_bin", "bias"))
 + geom_hline(yintercept=0, linetype="dashed")
 + geom_errorbar(aes(ymin="bias - 1.96*se", ymax="bias + 1.96*se"), width=0.3)
 + geom_point(aes(size="n"))
 + labs(x="Age (≥38 pooled)", y="Mean residual (actual - pred)", title="Bias by age", size="n")
 + theme_bw()).show()

# 3. Residuals vs previous RAPM (does the model over/under-shrink stars and weak players?)
(ggplot(main, aes("rapm_lag", "resid"))
 + geom_point(alpha=0.2) + geom_hline(yintercept=0, color="black")
 + geom_smooth(method="loess", color="red")
 + labs(x="Previous-season RAPM", y="Residual", title="Residuals vs previous RAPM")
 + theme_bw()).show()

# 4. Per-fold bias (drift over time)
(ggplot(by_fold[by_fold["model"] == "OLS (lag + age + draft)"], aes("fold", "bias", group=1))
 + geom_hline(yintercept=0, linetype="dashed") + geom_line() + geom_point()
 + labs(x="Test season", y="Mean residual", title="Bias by test season") + theme_bw()).show()

# 5. Biggest misses
print(main.reindex(main["resid"].abs().sort_values(ascending=False).index)
          [["fold", "player", "age", "rapm_lag", "pred", "actual", "resid"]].head(15).round(2))

#%%
# ================= POSTERIOR PREDICTIVE CHECK =================
# Simulate next-season RAPM from the model (mean + Gaussian noise), conditioned on each
# player's ACTUAL lag/age/draft inputs, and compare to the actual distribution.
#
# USE_OOF = False -> one model fit on all data (what goes into the simulation).
# USE_OOF = True  -> expanding-window fits, each season simulated from a model that
#                    never saw it (stricter test; first MIN_TRAIN_SEASONS seasons skipped).

USE_OOF = True
R = 200                  # number of replicated datasets
N_POOL_REPS = 20         # replicates pooled for the per-season density overlay
rng = np.random.default_rng(2024)

ppc = lag_df.dropna(subset=["rapm_next", "rapm_lag", "age_next", "draft_position"]).copy()
ppc["age_next"] = ppc["age_next"].astype(float)
seasons_ppc = sorted(ppc["season"].unique())

if not USE_OOF:
    full_fit = smf.ols(FORMULA, data=ppc).fit()
    eval_seasons = seasons_ppc
else:
    eval_seasons = seasons_ppc[MIN_TRAIN_SEASONS:]

QS = {"p10": 0.10, "p50": 0.50, "p90": 0.90}

def summarise(sims):
    """sims: (R, n) -> dict of per-replicate stats, each shape (R,)"""
    out = {"mean": sims.mean(axis=1), "sd": sims.std(axis=1, ddof=1)}
    for k, q in QS.items():
        out[k] = np.quantile(sims, q, axis=1)
    return out

def summarise_actual(x):
    out = {"mean": x.mean(), "sd": x.std(ddof=1)}
    for k, q in QS.items():
        out[k] = np.quantile(x, q)
    return out

stat_rows, hist_rows, actual_rows = [], [], []

for season in eval_seasons:
    test = ppc[ppc["season"] == season]
    label = test["season_afterwards"].iloc[0]           # the season being predicted

    if USE_OOF:
        train = ppc[ppc["season"] < season]             # "YYYY-YY" strings sort chronologically
        fit = smf.ols(FORMULA, data=train).fit()
    else:
        fit = full_fit

    mu = fit.predict(test).to_numpy()
    sigma = np.sqrt(fit.scale)
    sims = mu[None, :] + rng.normal(0, sigma, size=(R, len(mu)))   # (R, n)
    actual = test["rapm_next"].to_numpy()

    sim_stats = summarise(sims)
    act_stats = summarise_actual(actual)
    for stat in act_stats:
        stat_rows.append({
            "season": label, "stat": stat, "actual": act_stats[stat],
            "lo": np.quantile(sim_stats[stat], 0.025),
            "mid": np.median(sim_stats[stat]),
            "hi": np.quantile(sim_stats[stat], 0.975),
        })

    hist_rows.append(pd.DataFrame({"season": label, "source": "Simulated",
                                   "value": sims[:N_POOL_REPS].ravel()}))
    hist_rows.append(pd.DataFrame({"season": label, "source": "Actual", "value": actual}))

stats_df = pd.DataFrame(stat_rows)
hist_df = pd.concat(hist_rows, ignore_index=True)
stats_df["stat"] = pd.Categorical(stats_df["stat"], ["mean", "sd", "p10", "p50", "p90"])
stats_df["inside_band"] = (stats_df["actual"] >= stats_df["lo"]) & (stats_df["actual"] <= stats_df["hi"])

print(f"Mode: {'out-of-fold' if USE_OOF else 'in-sample'}")
print("Share of actual stats inside the 95% predictive band, by statistic:")
print(stats_df.groupby("stat", observed=True)["inside_band"].mean().round(2))

# ---------- 1. Per-season histograms: actual vs simulated ----------
actual_only = hist_df[hist_df["source"] == "Actual"]
sim_only = hist_df[hist_df["source"] == "Simulated"]

(ggplot()
 + geom_histogram(aes(x="value", y=after_stat("density")), data=actual_only,
                  bins=30, fill="steelblue", alpha=0.45)
 + geom_density(aes(x="value"), data=sim_only, color="red", size=0.8)
 + facet_wrap("season", scales="free_y")
 + labs(x="Next-season RAPM", y="Density",
        title="Posterior predictive check by season",
        subtitle="Blue bars = actual, red line = simulated from model")
 + theme_bw()).show()
# Quantile bands of next-season RAPM per season, actual vs simulated
q = (hist_df.groupby(["season", "source"])["value"]
            .quantile([0.05, 0.25, 0.5, 0.75, 0.95])
            .unstack()
            .reset_index())
q.columns = ["season", "source", "q05", "q25", "q50", "q75", "q95"]

colors = {"Actual": "steelblue", "Simulated": "red"}

(ggplot(q, aes(x="season", group="source", fill="source", color="source"))
 + geom_ribbon(aes(ymin="q05", ymax="q95"), alpha=0.15, color="none")   # 5th-95th percentile
 + geom_ribbon(aes(ymin="q25", ymax="q75"), alpha=0.30, color="none")   # 25th-75th percentile
 + geom_line(aes(y="q50"), size=1)                                       # median
 + scale_fill_manual(values=colors)
 + scale_color_manual(values=colors)
 + labs(x="Predicted season", y="Next-season RAPM",
        fill="", color="",
        title="Distribution of RAPM over time: actual vs simulated",
        subtitle="Line = median, dark band = middle 50% of players, light band = middle 90%")
 + theme_bw()
 + theme(axis_text_x=element_text(rotation=45, hjust=1),
         figure_size=(10, 5))).show()

# ---------- Q-Q plot: actual vs simulated quantiles ----------
# Dense grid in the middle, extra points in the tails
probs = np.unique(np.concatenate([
    np.linspace(0.01, 0.99, 99),
    [0.001, 0.0025, 0.005, 0.995, 0.9975, 0.999],
]))

qq = pd.DataFrame({
    "prob": probs,
    "simulated": np.quantile(sim_only["value"], probs),
    "actual": np.quantile(actual_only["value"], probs),
})
qq["diff"] = qq["actual"] - qq["simulated"]

lim = (min(qq["simulated"].min(), qq["actual"].min()) - 0.5,
       max(qq["simulated"].max(), qq["actual"].max()) + 0.5)

(ggplot(qq, aes("simulated", "actual"))
 + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey")
 + geom_point(color="steelblue", size=2)
 + coord_equal(xlim=lim, ylim=lim)
 + labs(x="Simulated RAPM quantile", y="Actual RAPM quantile",
        title="Q-Q plot: actual vs simulated next-season RAPM",
        subtitle="On the dashed line = distributions match")
 + theme_bw()).show()

# Detrended version: easier to see where the mismatch is
(ggplot(qq, aes("prob", "diff"))
 + geom_hline(yintercept=0, linetype="dashed", color="grey")
 + geom_line(color="steelblue") + geom_point(color="steelblue", size=1.5)
 + labs(x="Quantile level", y="Actual - simulated quantile",
        title="Q-Q difference by quantile level",
        subtitle="Above 0 = real league has higher values than the model produces")
 + theme_bw()).show()


# ---------- 4. Pooled across all seasons ----------
pooled_actual = actual_only["value"].to_numpy()
pooled_sim = sim_only["value"].to_numpy()
pooled = pd.DataFrame({
    "source": ["Actual"] * len(pooled_actual) + ["Simulated"] * len(pooled_sim),
    "value": np.concatenate([pooled_actual, pooled_sim]),
})
(ggplot(pooled, aes("value", color="source"))
 + geom_density(size=1)
 + labs(x="Next-season RAPM", title="Pooled predictive check (all seasons)")
 + theme_bw()).show()

# Tail check: how often do we get extreme players?
for thr in (3, -3):
    act = np.mean(pooled_actual > thr) if thr > 0 else np.mean(pooled_actual < thr)
    sim = np.mean(pooled_sim > thr) if thr > 0 else np.mean(pooled_sim < thr)
    print(f"P(RAPM {'>' if thr > 0 else '<'} {thr}): actual={act:.4f}, simulated={sim:.4f}")

#%%
# ================= FIT ON ALL DATA AND SAVE FOR THE SIMULATION =================
MODEL_DIR = Path("../../free_agency_refactor/free_agency/samplers/next_season_rapm_model")

lag_fit = lag_df.reset_index(drop=True)
rapm_model = NextSeasonRAPMModel.fit(lag_fit)
rapm_model.save(MODEL_DIR)
