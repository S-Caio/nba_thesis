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
data["poss"] = data["possessions"] / 1000   # thousands of possessions played this season
data["poss2"] = data["poss"] ** 2
data["logposs"] = np.log(data["possessions"])
print("possessions: min", data["possessions"].min(), " share < 100:", (data["possessions"] < 100).mean().round(3))
data["is_rookie"] = data["is_rookie"].astype(int)
data[TARGET] = data[TARGET].astype(int)

# League RANK of theta (user request 2026-12-13): theta_pct = percentile of theta_filt among all players who played that
# season (build_exit_table.py). Quintiles use FIXED cut points 0.2/0.4/0.6/0.8 on that within-season percentile, so
# no information crosses folds; the bottom quintile is the omitted group.
data["pct"] = data["theta_pct"]
for q in range(2, 6):
    data[f"q{q}"] = (np.ceil(data["pct"] * 5).clip(1, 5) == q).astype(int)
QUINT = ["q2", "q3", "q4", "q5"]

CONTROLS = ["age_c", "age_c2", "collapse_years", "is_rookie"]
# EXPORTED model (user decision 2026-12-13): theta_c + possessions played this season (linear, thousands) + controls,
# same order as ExitFeatureBuilder. Out of fold it cuts log loss from 0.341 (theta only) to 0.268 (record section 18).
# Possessions enter the EXIT model only. In the simulation they are set by the agents' lineup choices, so benching
# a player raises his exit risk (as in the NBA, where teams end careers by not playing players).
FEATURES = ["theta", "poss"] + CONTROLS
FEATURE_SETS = {"theta": ["theta"] + CONTROLS,                    # level relative to the league mean
                "pct": ["pct"] + CONTROLS,            # rank, linear in the log-odds
                "quintile": QUINT + CONTROLS,         # rank, coarse and free shape
                "theta+pct": ["theta", "pct"] + CONTROLS,   # does rank add to level?
                # Playing time this season (user decision 2026-12-13: allowed in the exit model only)
                "theta+poss": FEATURES,                          # exported
                "theta+logposs": ["theta", "logposs"] + CONTROLS,
                "theta+poss+poss2": ["theta", "poss", "poss2"] + CONTROLS,
                # Comparison only: the own-RAPM + possessions inputs (not used in the simulation)
                "rapm+poss": ["rapm", "poss"] + CONTROLS}
ALL_FEATS = sorted({f for fs in FEATURE_SETS.values() for f in fs})
data = data.dropna(subset=ALL_FEATS + [TARGET])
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
            elif name == "Random forest" and set_name != "theta":
                continue                                           # RF only as a nonlinearity check on the baseline
            else:
                model.fit(train[feats], ytr)
                p = model.predict_proba(test[feats])[:, 1]
                name = f"{name} ({set_name})"
            rows.append(pd.DataFrame({"season": test_season, "model": name,
                                      "y": yte.values, "p": p, "pct": test["pct"].values}))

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

calib = (oof[oof["model"].str.endswith(("(theta)", "(theta+poss)"))]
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

# ---------- EXIT RATE BY TALENT DECILE (league rank of theta) ----------
# Observed vs mean predicted P(last season) by decile of the within-season percentile: does each model get the
# SHAPE of the hazard in talent (e.g. a steep rise at the bottom)? Out-of-fold predictions.
oof["decile"] = np.ceil(oof["pct"] * 10).clip(1, 10).astype(int)
dec = (oof.groupby(["model", "decile"])
          .agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"), k=("y", "sum")).reset_index())
dec["lo"], dec["hi"] = proportion_confint(dec["k"], dec["n"], method="wilson")
print("\nObserved vs predicted exit rate by talent decile (out of fold):")
print(dec.pivot(index="decile", columns="model", values="pred").assign(observed=dec.groupby("decile")["obs"].first())
         .round(3).to_string())
dec_plot = (ggplot(dec[dec["model"] != "Base rate"], aes("decile", "obs"))
 + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.2, color="grey")
 + geom_point(color="black")
 + geom_line(aes(y="pred", color="model"))
 + facet_wrap("~model")
 + scale_x_continuous(breaks=list(range(1, 11)))
 + labs(x="Talent decile within season (1 = lowest theta_filt among players who played)",
        y="P(last season)", title="Exit rate by league rank: observed (points, 95% CI) vs predicted (line), out of fold")
 + theme_bw() + theme(legend_position="none", figure_size=(11, 6)))
for ext in ("png", "pdf"):
    dec_plot.save(f"{PLOT_DIR}/exit_by_talent_decile.{ext}", dpi=150, verbose=False)

#%%
import joblib
from pathlib import Path

from free_agency.useful_objects.create_exit_features import ExitFeatureBuilder

MODEL_DIR = Path("../../free_agency_refactor/free_agency/samplers/player_exit_model")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

raw_cols = ["theta", "possessions", "age", "collapse_years", "is_rookie"]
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
