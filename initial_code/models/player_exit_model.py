#%%
# Exit model: P(this is the player's last NBA season). Fitted on exit_model_data.csv
# (built by processing/build_exit_table.py).
import pandas as pd
import numpy as np
from plotnine import *

df = pd.read_csv("../data/processed/exit_model_data.csv")

#%%
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, brier_score_loss
from statsmodels.stats.proportion import proportion_confint

TARGET = "is_player_last_season"
BASE_SEASONS = 2          # seasons of training data before the first test fold

# ---------- FEATURES ----------
LAST_LABELLED_SEASON = 2016    # 2017 has no "next season", so its exit label is meaningless

data = df.copy()
data = data[data["season"] <= LAST_LABELLED_SEASON].copy()
data["age_c"] = data["age"] - 27            # fixed centring constant (no leakage); keeps age / age^2 less collinear
data["age_c2"] = data["age_c"] ** 2
# theta = E[theta_t | own RAPM up to t] from the state-space filter (state_space_re.py), CENTRED on the season's
# possession-weighted league mean (theta_c, build_exit_table.py; user decision 2026-12-11): exit depends on talent
# relative to the league. A regression calibration proxy for true talent. Possessions are left out as a predictor
# on purpose: in the simulation they are chosen by the agents, who could then decide exits through minutes.
data["theta"] = data["theta_c"]
data["poss"] = data["possessions"] / 1000   # comparison only (thousands of possessions)
data["is_rookie"] = data["is_rookie"].astype(int)
data[TARGET] = data[TARGET].astype(int)

FEATURES = ["theta", "age_c", "age_c2", "collapse_years", "is_rookie"]   # same order as ExitFeatureBuilder
# Comparison only: the own-RAPM + possessions inputs (not used in the simulation)
FEATURE_SETS = {"theta": FEATURES,
                "rapm+poss": ["rapm", "poss", "age_c", "age_c2", "collapse_years", "is_rookie"]}
data = data.dropna(subset=FEATURES + FEATURE_SETS["rapm+poss"] + [TARGET])
assert not data.duplicated(["player", "season"]).any(), "duplicate player-seasons"
# data[data.duplicated(["player", "season"])]

print(data.groupby("season")[TARGET].agg(["size", "mean"]))   # base rate per season
#%%
# ---------- MODELS ----------
def make_models(train):
    return {
        "Base rate": None,   # handled separately: constant training mean
        "Logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1e6, max_iter=1000)),         # effectively unpenalised
        "Random forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=30,             # big leaves -> smoother probabilities
            max_features="sqrt", n_jobs=-1, random_state=0),
    }

# ---------- EXPANDING-WINDOW TEMPORAL CV ----------
seasons = sorted(data["season"].unique())
rows = []
for test_season in seasons[BASE_SEASONS:]:
    train = data[data["season"] < test_season]
    test = data[data["season"] == test_season]
    ytr, yte = train[TARGET], test[TARGET]
    for set_name, feats in FEATURE_SETS.items():
        for name, model in make_models(train).items():
            if model is None:
                if set_name != "theta":
                    continue                                       # base rate does not depend on the features
                p = np.full(len(test), ytr.mean())
            else:
                model.fit(train[feats], ytr)
                p = model.predict_proba(test[feats])[:, 1]
                name = f"{name} ({set_name})"
            rows.append(pd.DataFrame({"season": test_season, "model": name,
                                      "y": yte.values, "p": p}))

oof = pd.concat(rows, ignore_index=True)

# ---------- LOG SCORE ----------
def score(g):
    return pd.Series({"n": len(g),
                      "log_loss": log_loss(g["y"], g["p"], labels=[0, 1]),
                      "brier": brier_score_loss(g["y"], g["p"])})

by_fold = oof.groupby(["model", "season"]).apply(score).reset_index()
pooled = oof.groupby("model").apply(score).reset_index()

print(by_fold.pivot(index="season", columns="model", values="log_loss").round(4))
print("\nPOOLED out-of-fold:")
print(pooled.round(4))

# ---------- CALIBRATION PLOT ----------
def calib_table(g, n_bins=10):
    g = g.copy()
    g["bin"] = pd.qcut(g["p"], n_bins, duplicates="drop")      # equal-count bins
    t = (g.groupby("bin", observed=True)
           .agg(mean_pred=("p", "mean"), obs=("y", "mean"),
                n=("y", "size"), k=("y", "sum")).reset_index(drop=True))
    t["lo"], t["hi"] = proportion_confint(t["k"], t["n"], method="wilson")
    return t

calib = (oof[oof["model"].str.endswith("(theta)")]
         .groupby("model").apply(calib_table).reset_index(level=0))

calib_plot = (ggplot(calib, aes("mean_pred", "obs"))
 + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey")
 + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.01, color="grey")
 + geom_line(aes(color="model"))
 + geom_point(aes(color="model", size="n"))
 + facet_wrap("~model")
 + coord_equal(xlim=(0, 1), ylim=(0, 1))
 + labs(x="Mean predicted P(last season)", y="Observed frequency",
        title="Out-of-fold calibration (temporal CV)", size="Players")
 + theme_bw() + theme(legend_position="none", figure_size=(9, 4.5)))
PLOT_DIR = "../results/player_exit"
for ext in ("png", "pdf"):
    calib_plot.save(f"{PLOT_DIR}/exit_calibration.{ext}", dpi=150, verbose=False)

#%%
import joblib
from pathlib import Path

from free_agency.useful_objects.create_exit_features import ExitFeatureBuilder

MODEL_DIR = Path("../../free_agency_refactor/free_agency/samplers/player_exit_model")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

raw_cols = ["theta", "age", "collapse_years", "is_rookie"]
train_df = df.drop(columns="theta_filt").rename(columns={"theta_c": "theta"})    # centred belief (see above)
train_df = train_df[train_df["season"] <= 2016].dropna(subset=raw_cols + ["is_player_last_season"])
y = train_df["is_player_last_season"].astype(int)

builder = ExitFeatureBuilder()
X = builder.fit_transform(train_df[raw_cols])

model = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=1000))
model.fit(X, y)

joblib.dump(model, MODEL_DIR / "player_exit_model.joblib")
joblib.dump(builder, MODEL_DIR / "exit_feature_builder.joblib")

m2 = joblib.load(MODEL_DIR / "player_exit_model.joblib")
b2 = joblib.load(MODEL_DIR / "exit_feature_builder.joblib")
p_new = m2.predict_proba(b2.transform(train_df[raw_cols]))[:, 1]
assert np.allclose(p_new, model.predict_proba(X)[:, 1])
