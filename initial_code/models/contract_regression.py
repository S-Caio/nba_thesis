#%%
# Contract models (contract length "collapse_years" or salary bucket "salary_category", set by TARGET):
# compares ordered logit, multinomial logit and random forest out of fold, then refits the
# random forest on all data and saves it with its preprocessing for the simulation.
# Reads contract_data_merged_cleaned.csv (built by processing/build_contract_table.py).
import sys
import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from free_agency.useful_objects.player_models import prepare_features
from free_agency.useful_objects.pmf_sampling import load_pmf, sample_pmf

fit_df = pd.read_csv("../data/processed/contract_data_merged_cleaned.csv")
# Talent input: theta_pred = E[theta_s | own RAPM up to s-1] from the state-space filter, a regression
# calibration proxy for true talent (see processing/build_contract_table.py). rapm_lag / poss_lag in the table
# are not used: raw RAPM is attenuated, and possessions are chosen by the agents in the simulation.

#%% Feature engineering (unchanged)
fit_df["age_squared"] = fit_df["age"] ** 2
fit_df["draft_number_squared"] = fit_df["draft_number"] ** 2
fit_df["new_CBA"] = np.where(fit_df["season"] >= 2016, 1, 0)
fit_df["undrafted"] = np.where(fit_df["draft_number"] == 61, 1, 0)
fit_df["is_rookie_undrafted"] = fit_df["is_rookie"] * fit_df["undrafted"]

#%% Target selection
# "collapse_years"  : years until contract collapse (original task)
# "salary_category" : salary bucket, same features PLUS collapse_years as an extra predictor
# Optional command-line override: python contract_regression.py collapse_years. Only these two values are accepted,
# so an interactive kernel's own argv (e.g. "--f=kernel.json") falls back to the default.
TARGET = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("collapse_years", "salary_category") else "salary_category"
# Low -> high order of the target's categories. Required when the target is not numeric
# (e.g. ["min", "low", "mid", "high", "max"]); leave None for numeric targets.
TARGET_ORDER = None

raw = fit_df[TARGET]
if raw.isna().any():
    raise ValueError(f"{raw.isna().sum()} missing values in '{TARGET}': drop or impute them first.")
if TARGET_ORDER is not None:
    levels = np.array(TARGET_ORDER)
elif pd.api.types.is_numeric_dtype(raw):
    levels = np.sort(raw.unique())
else:
    raise ValueError(f"'{TARGET}' is not numeric, so set TARGET_ORDER (low -> high). "
                     f"Values found: {sorted(map(str, raw.unique()))}")
if pd.api.types.is_numeric_dtype(levels) and np.all(levels % 1 == 0):
    levels, raw = levels.astype(int), raw.astype(int)

fit_df["y"] = pd.Categorical(raw, categories=list(levels), ordered=True)
if fit_df["y"].isna().any():
    raise ValueError(f"'{TARGET}' has values that are not in TARGET_ORDER / the observed levels.")
K = len(levels)
# Numeric value of each category, used only for the MAE metric (rank 0..K-1 if not numeric)
level_values = levels.astype(float) if pd.api.types.is_numeric_dtype(levels) else np.arange(K, dtype=float)
level_labels = [f"{lv}y" for lv in levels] if TARGET == "collapse_years" else [str(lv) for lv in levels]

EXTRA_FEATURES = {"collapse_years": [], "salary_category": ["collapse_years"]}[TARGET]
DESIGN_COLS = [
    "theta_pred", "age", "age_squared", "is_rookie", "missing_lag_vet", "new_CBA",
    "year_of_contract_collapse", "draft_number", "draft_number_squared",
    "undrafted", "is_rookie_undrafted",
] + EXTRA_FEATURES
CONTINUOUS_COLUMNS = ["theta_pred", "age", "age_squared", "year_of_contract_collapse",
                      "draft_number", "draft_number_squared"] + EXTRA_FEATURES
print(f"Target: {TARGET} | levels (low -> high): {[str(l) for l in levels]} | {len(DESIGN_COLS)} features")

# Evaluation scheme:
#   "loso"    = leave-one-season-out (train on all other seasons, incl. future ones)
#   "forward" = expanding window (train only on seasons BEFORE the test season)
EVAL_SCHEME = "forward"
MIN_TRAIN_SEASONS = 5      # forward only: skip test seasons with fewer prior seasons than this

#%% Metrics (unchanged)
def scores(probs, y_codes, values):
    n, k = probs.shape
    onehot = np.eye(k)[y_codes]
    return {
        "logloss": -np.mean(np.log(np.clip(probs[np.arange(n), y_codes], 1e-12, None))),
        "rps": np.mean(np.sum((np.cumsum(probs, 1) - np.cumsum(onehot, 1))[:, :-1] ** 2, axis=1) / (k - 1)),
        "mae": np.mean(np.abs(probs @ values - values[y_codes])),
        "acc": np.mean(probs.argmax(1) == y_codes),
    }

#%% Models: each takes (train, test) and returns an (n_test, K) probability matrix
#   whose columns follow `levels`.
def _prep(train, test, cols=DESIGN_COLS, cont=CONTINUOUS_COLUMNS, scale=True):
    Xtr, Xte = train[cols].astype(float).copy(), test[cols].astype(float).copy()
    # Early forward folds can have constant columns (e.g. new_CBA is 0 before 2016): drop them
    keep = Xtr.columns[Xtr.nunique() > 1]
    Xtr, Xte = Xtr[keep], Xte[keep]
    if scale:  # standardise using TRAIN statistics only
        c = [col for col in cont if col in keep]
        mu, sd = Xtr[c].mean(), Xtr[c].std()
        Xtr[c], Xte[c] = (Xtr[c] - mu) / sd, (Xte[c] - mu) / sd
    return Xtr, Xte


def _align(probs, classes, k=K):
    """Place probs into a full (n, k) matrix; classes absent from the training
    fold get probability 0."""
    out = np.zeros((probs.shape[0], k))
    out[:, np.asarray(classes, dtype=int)] = probs
    return out


def predict_ordered(train, test):
    Xtr, Xte = _prep(train, test)
    ytr = train["y"].cat.remove_unused_categories()      # thresholds need observed classes
    res = OrderedModel(ytr, Xtr, distr="logit").fit(method="bfgs", disp=False)
    seen = np.unique(train["y"].cat.codes.to_numpy())
    return _align(np.asarray(res.predict(Xte)), seen)


def predict_multinomial(train, test):
    Xtr, Xte = _prep(train, test)
    # C is huge so this is effectively unpenalised, like the ordered logit.
    clf = LogisticRegression(C=1e6, max_iter=5000)
    clf.fit(Xtr, train["y"].cat.codes.to_numpy())
    return _align(clf.predict_proba(Xte), clf.classes_)


RF_PARAMS = dict(n_estimators=500, min_samples_leaf=10, n_jobs=-1, random_state=0)


def predict_rf(train, test):
    Xtr, Xte = _prep(train, test, scale=False)   # trees don't need scaling
    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(Xtr, train["y"].cat.codes.to_numpy())
    return _align(clf.predict_proba(Xte), clf.classes_)


def predict_baseline(train, test):
    freq = train["y"].value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    return np.tile(freq, (len(test), 1))


#%% Nested CV: tune hyperparameters INSIDE each outer fold
# For every outer training set we run an inner CV over a grid, pick the best combination by
# TUNE_METRIC (lower is better), refit on the whole outer training set with it, and only then
# predict the outer test season. The outer test season is never seen while tuning.
#   forward scheme -> inner folds are also forward-chaining (validate on the last N_INNER
#                     training seasons, each using only earlier seasons for fitting)
#   loso scheme    -> inner folds are grouped by season (GroupKFold)
import itertools
from sklearn.model_selection import GroupKFold
from scipy.optimize import minimize
from scipy.special import expit

TUNE_GRID_RF = {
    "min_samples_leaf": [5, 10, 20, 40],
    "max_features": ["sqrt", 0.5],
}
# Ridge strength for both logit models. Objective = sum of negative log-likelihood
# + 0.5 * alpha * ||coefficients||^2 (alpha = 1/C in sklearn terms). alpha = 0 is unpenalised.
TUNE_GRID_LOGIT = {"alpha": [0, 1, 10, 100, 1000]}
TUNE_METRIC = "rps"            # "rps", "logloss" or "mae" (lower is better)
TUNE_TREES = 200               # fewer trees while searching; the final refit uses RF_PARAMS
N_INNER = 3                    # forward: number of validation seasons; loso: folds = N_INNER + 2
MIN_INNER_TRAIN_SEASONS = 2    # forward: minimum earlier seasons needed to fit an inner fold


def inner_splits(train):
    seasons = train["season"].to_numpy()
    uniq = np.sort(np.unique(seasons))
    if EVAL_SCHEME == "forward":
        splits = []
        for v in uniq[-N_INNER:]:
            if (uniq < v).sum() >= MIN_INNER_TRAIN_SEASONS:
                splits.append((np.where(seasons < v)[0], np.where(seasons == v)[0]))
        return splits
    n_splits = min(N_INNER + 2, len(uniq))
    if n_splits < 2:
        return []
    return list(GroupKFold(n_splits=n_splits).split(train, groups=seasons))


def tune(train, fit_predict, grid):
    """Inner-CV grid search. fit_predict(tr, va, **params) -> (n_va, K) probabilities.
    Returns (best_params, results_df); ({}, None) if no inner folds can be formed."""
    splits = inner_splits(train)
    if not splits:
        return {}, None
    keys = list(grid)
    results = []
    for vals in itertools.product(*grid.values()):
        params = dict(zip(keys, vals))
        fold_scores = []
        for tr_idx, va_idx in splits:
            tr, va = train.iloc[tr_idx], train.iloc[va_idx]
            probs = fit_predict(tr, va, **params)
            fold_scores.append(scores(probs, va["y"].cat.codes.to_numpy(), level_values)[TUNE_METRIC])
        results.append({"params": params, "inner_score": float(np.mean(fold_scores))})
    best = min(results, key=lambda r: r["inner_score"])
    res_df = pd.DataFrame([{**r["params"], "inner_score": r["inner_score"]} for r in results])
    return best["params"], res_df.sort_values("inner_score").reset_index(drop=True)


# ---- Random forest ----
def rf_fit_predict(train, test, trees=None, **params):
    Xtr, Xte = _prep(train, test, scale=False)
    kw = {**RF_PARAMS, **params}
    if trees is not None:
        kw["n_estimators"] = trees
    clf = RandomForestClassifier(**kw)
    clf.fit(Xtr, train["y"].cat.codes.to_numpy())
    return _align(clf.predict_proba(Xte), clf.classes_)


def tune_rf(train):
    return tune(train, lambda tr, va, **p: rf_fit_predict(tr, va, trees=TUNE_TREES, **p), TUNE_GRID_RF)


# ---- Multinomial logit with ridge penalty ----
def multinomial_fit_predict(train, test, alpha=0):
    Xtr, Xte = _prep(train, test)
    C = 1.0 / alpha if alpha > 0 else 1e6
    clf = LogisticRegression(C=C, max_iter=5000)
    clf.fit(Xtr, train["y"].cat.codes.to_numpy())
    return _align(clf.predict_proba(Xte), clf.classes_)


# ---- Ordered logit with ridge penalty (statsmodels' OrderedModel has no penalty option) ----
# Thresholds are parametrised as theta_0 = a_0, theta_k = theta_{k-1} + exp(a_k) so they stay
# ordered. Thresholds are not penalised. At alpha = 0 this matches statsmodels' OrderedModel.
def _ordered_obj(par, X, y, K, alpha):
    n, p = X.shape
    beta, a = par[:p], par[p:]
    inc = np.exp(a[1:])
    theta = np.cumsum(np.concatenate([a[:1], inc]))               # (K-1,) increasing
    eta = X @ beta
    th_ext = np.concatenate([[-np.inf], theta, [np.inf]])        # category c sits in (th_ext[c], th_ext[c+1])
    Fu, Fl = expit(th_ext[y + 1] - eta), expit(th_ext[y] - eta)
    pr = np.clip(Fu - Fl, 1e-12, None)
    nll = -np.sum(np.log(pr)) + 0.5 * alpha * np.sum(beta ** 2)

    fu, fl = Fu * (1 - Fu), Fl * (1 - Fl)
    g_beta = X.T @ ((fu - fl) / pr) + alpha * beta
    g_theta = np.zeros(K - 1)
    up, lo = y <= K - 2, y >= 1
    g_theta += np.bincount(y[up], weights=(-fu / pr)[up], minlength=K - 1)
    g_theta += np.bincount(y[lo] - 1, weights=(fl / pr)[lo], minlength=K - 1)
    g_a0 = g_theta.sum()
    g_am = inc * np.cumsum(g_theta[::-1])[::-1][1:]
    return nll, np.concatenate([g_beta, [g_a0], g_am])


def ordered_fit_predict(train, test, alpha=0):
    Xtr, Xte = _prep(train, test)
    ycodes = train["y"].cat.codes.to_numpy()
    classes = np.unique(ycodes)                                    # classes seen in this fold
    y = np.searchsorted(classes, ycodes)
    Ke = len(classes)
    out = np.zeros((len(Xte), K))
    if Ke < 2:
        out[:, classes[0]] = 1.0
        return out
    cum = np.clip(np.cumsum(np.bincount(y, minlength=Ke) / len(y))[:-1], 1e-3, 1 - 1e-3)
    th0 = np.log(cum / (1 - cum))
    x0 = np.concatenate([np.zeros(Xtr.shape[1]), [th0[0]],
                         np.log(np.clip(np.diff(th0), 1e-3, None))])
    fit = minimize(_ordered_obj, x0, args=(Xtr.to_numpy(), y, Ke, alpha), jac=True, method="L-BFGS-B")
    p = Xtr.shape[1]
    beta, a = fit.x[:p], fit.x[p:]
    theta = np.cumsum(np.concatenate([a[:1], np.exp(a[1:])]))
    F = expit(theta[None, :] - (Xte.to_numpy() @ beta)[:, None])
    probs = np.diff(np.hstack([np.zeros((len(Xte), 1)), F, np.ones((len(Xte), 1))]), axis=1)
    return _align(probs, classes)


# ---- Wrapper: tune inside the fold, refit, predict ----
tuning_logs = {}


def make_tuned(name, fit_predict, grid, tune_fit_predict=None):
    tuning_logs[name] = []
    tfp = tune_fit_predict or fit_predict

    def predict(train, test):
        best, res = tune(train, tfp, grid)
        tuning_logs[name].append({"test_season": test["season"].iloc[0], **best,
                                  "inner_score": None if res is None else res["inner_score"].iloc[0]})
        return fit_predict(train, test, **best)
    return predict


# ---- XGBoost ----
XGB_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  tree_method="hist", n_jobs=8, random_state=0)
TUNE_GRID_XGB = {"max_depth": [2, 3, 4], "n_estimators": [200, 500]}


def xgb_fit_predict(train, test, **params):
    Xtr, Xte = _prep(train, test, scale=False)                   # trees don't need scaling
    codes = train["y"].cat.codes.to_numpy()
    classes = np.unique(codes)                                     # XGBoost needs labels 0..k-1: remap
    clf = XGBClassifier(**{**XGB_PARAMS, **params})
    clf.fit(Xtr, np.searchsorted(classes, codes))
    return _align(clf.predict_proba(Xte), classes)


predict_xgb_tuned = make_tuned("xgboost_tuned", xgb_fit_predict, TUNE_GRID_XGB)
predict_rf_tuned = make_tuned("random_forest_tuned", rf_fit_predict, TUNE_GRID_RF,
                              lambda tr, va, **p: rf_fit_predict(tr, va, trees=TUNE_TREES, **p))
predict_multinomial_tuned = make_tuned("multinomial_logit_tuned", multinomial_fit_predict, TUNE_GRID_LOGIT)
predict_ordered_tuned = make_tuned("ordered_logit_tuned", ordered_fit_predict, TUNE_GRID_LOGIT)


MODELS = {
    "ordered_logit": predict_ordered,
    "multinomial_logit": predict_multinomial,
    "random_forest": predict_rf,
    "ordered_logit_tuned": predict_ordered_tuned,
    "multinomial_logit_tuned": predict_multinomial_tuned,
    "random_forest_tuned": predict_rf_tuned,
    "xgboost": xgb_fit_predict,
    "xgboost_tuned": predict_xgb_tuned,
    "baseline": predict_baseline,
}

#%% Out-of-fold evaluation for every model (scheme set by EVAL_SCHEME)
rows = []
oof_probs = {name: [] for name in MODELS}
all_y, idx = [], []

seasons = sorted(fit_df["season"].unique())
for i, s in enumerate(seasons):
    if EVAL_SCHEME == "forward":
        if i < MIN_TRAIN_SEASONS:
            continue
        train = fit_df[fit_df["season"] < s]
    else:
        train = fit_df[fit_df["season"] != s]
    test = fit_df[fit_df["season"] == s]
    yc = test["y"].cat.codes.to_numpy()
    all_y.append(yc)
    idx.append(test.index)

    for name, fn in MODELS.items():
        probs = fn(train, test)
        oof_probs[name].append(probs)
        rows.append({"season": s, "model": name, "n": len(test), **scores(probs, yc, level_values)})

per_season = pd.DataFrame(rows)
print(per_season.round(3).to_string(index=False))

#%% Which hyperparameters did the inner CV pick in each outer fold?
for name, log in tuning_logs.items():
    tdf = pd.DataFrame(log)
    print(f"\n=== {name}: hyperparameters chosen by inner CV, per outer test season ===")
    print(tdf.round(4).to_string(index=False))
    for col in tdf.columns.difference(["test_season", "inner_score"]):
        print(f"{col} chosen: " + ", ".join(f"{k} (x{v})" for k, v in tdf[col].value_counts().items()))

#%% Pooled out-of-fold comparison
Y = np.concatenate(all_y)
P = {name: np.vstack(chunks) for name, chunks in oof_probs.items()}

summary = pd.DataFrame({name: scores(P[name], Y, level_values) for name in MODELS}).T
summary["logloss_skill"] = 1 - summary["logloss"] / summary.loc["baseline", "logloss"]
summary["rps_skill"] = 1 - summary["rps"] / summary.loc["baseline", "rps"]
print(f"\nPooled out-of-fold results ({EVAL_SCHEME})")
print(summary.round(3).to_string())

# Mean of per-season scores (less dominated by large seasons)
print("\nMean of per-season scores")
print(per_season.groupby("model")[["logloss", "rps", "mae", "acc"]].mean().round(3).to_string())

#%% Calibration data
import os
from plotnine import (ggplot, aes, geom_abline, geom_line, geom_point, geom_ribbon,
                      facet_wrap, labs, theme_bw, theme)

PLOT_DIR = f"../results/contract_calibration/{TARGET}"
os.makedirs(PLOT_DIR, exist_ok=True)
CAL_MODELS = [m for m in MODELS if m != "baseline"]

oof = fit_df.loc[np.concatenate(idx)].copy()
oof["group"] = np.select([oof["is_rookie"], oof["missing_lag_vet"]],
                         ["rookie", "missing_lag_vet"], "has_lag")

# Long format: one row per (observation, model, level) with predicted prob and 0/1 outcome
frames = []
for name in CAL_MODELS:
    d = pd.DataFrame(P[name], columns=range(K))
    d["model"] = name
    d["season"] = oof["season"].to_numpy()
    d["group"] = oof["group"].to_numpy()
    d["row"] = np.arange(len(d))
    frames.append(d.melt(id_vars=["model", "season", "group", "row"],
                         var_name="j", value_name="pred"))
cal = pd.concat(frames, ignore_index=True)
cal["obs"] = (Y[cal["row"].to_numpy()] == cal["j"].to_numpy()).astype(float)
cal["level"] = pd.Categorical([level_labels[j] for j in cal["j"]],
                              categories=level_labels, ordered=True)
cal["model"] = pd.Categorical(cal["model"], categories=CAL_MODELS, ordered=True)

#%% Calibration tables
def calib_wide(df, by):
    """Mean predicted / observed frequency of each level, by the `by` column."""
    g = (df.groupby([by, "level"], observed=True)
           .agg(pred=("pred", "mean"), obs=("obs", "mean")).reset_index())
    g["txt"] = g["pred"].map("{:.2f}".format) + " / " + g["obs"].map("{:.2f}".format)
    w = g.pivot(index=by, columns="level", values="txt")
    w.columns = [f"{c} (pred/obs)" for c in w.columns]
    return w

# Overall (all out-of-fold predictions pooled): numeric version, one row per model x level
overall = (cal.groupby(["model", "level"], observed=True)
              .agg(pred=("pred", "mean"), obs=("obs", "mean")).reset_index())
overall["pred_minus_obs"] = overall["pred"] - overall["obs"]
print("\n=== Overall calibration (mean predicted vs observed frequency) ===")
print(overall.round(3).to_string(index=False))

for name in CAL_MODELS:
    sub = cal[cal["model"] == name]
    print(f"\n=== {name}: by season (pred / obs) ===")
    print(calib_wide(sub, "season").to_string())
    print(f"\n=== {name}: by group (pred / obs) ===")
    print(calib_wide(sub, "group").to_string())

#%% Calibration plots (plotnine)
# 1) Reliability diagram: bin predicted probability into quantile bins, compare to observed rate.
N_BINS = 8
cal["bin"] = (cal.groupby(["model", "level"], observed=True)["pred"]
                 .transform(lambda x: pd.qcut(x, N_BINS, labels=False, duplicates="drop")))
rel = (cal.groupby(["model", "level", "bin"], observed=True)
          .agg(pred=("pred", "mean"), obs=("obs", "mean"), n=("obs", "size")).reset_index())
rel["se"] = np.sqrt(rel["obs"] * (1 - rel["obs"]) / rel["n"])   # binomial SE (ignores clustering)
rel["lo"] = (rel["obs"] - 1.96 * rel["se"]).clip(lower=0)
rel["hi"] = rel["obs"] + 1.96 * rel["se"]

rel_plot = (
    ggplot(rel, aes("pred", "obs", color="model", fill="model"))
    + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey")
    + geom_ribbon(aes(ymin="lo", ymax="hi"), alpha=0.08, color="none")
    + geom_line()
    + geom_point(size=2)
    + facet_wrap("~level", scales="free")
    + labs(x="Mean predicted probability", y="Observed frequency",
           title=f"Reliability by category: {TARGET}")
    + theme_bw()
    + theme(figure_size=(11, 7))
)
for ext in ("png", "pdf"):
    rel_plot.save(os.path.join(PLOT_DIR, f"calibration_reliability.{ext}"), dpi=150, verbose=False)

# 2) Predicted vs observed frequency by season, one panel per level
by_season = (cal.groupby(["model", "season", "level"], observed=True)
                .agg(pred=("pred", "mean"), obs=("obs", "mean")).reset_index())
obs_line = (by_season.groupby(["season", "level"], observed=True)["obs"].first().reset_index())

season_plot = (
    ggplot()
    + geom_line(by_season, aes("season", "pred", color="model"), alpha=0.9)
    + geom_line(obs_line, aes("season", "obs"), color="black", size=1.1)
    + geom_point(obs_line, aes("season", "obs"), color="black", size=1.5)
    + facet_wrap("~level", scales="free_y")
    + labs(x="Season", y="Frequency", color="Model",
           title="Predicted (colored) vs observed (black) frequency by season")
    + theme_bw()
    + theme(figure_size=(11, 7))
)
for ext in ("png", "pdf"):
    season_plot.save(os.path.join(PLOT_DIR, f"calibration_by_season.{ext}"), dpi=150, verbose=False)

#%% Optional: RF feature importances on the full data
# rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=10, n_jobs=-1, random_state=0)
# rf.fit(fit_df[DESIGN_COLS].astype(float), fit_df["y"].cat.codes)
# print(pd.Series(rf.feature_importances_, index=DESIGN_COLS).sort_values(ascending=False))

#%% Bootstrap SEs: handles dependence from repeated players AND shared seasons
# Rows are not independent in two ways: the same player appears in several seasons, and
# all players in a season share that season's conditions. We use a "pigeonhole" (two-way)
# bootstrap: resample players and seasons independently; a row's weight is
# (times its player was drawn) x (times its season was drawn).
B_REPS = 2000
PLAYER_COL = "player"
SEASON_COL = "season"
METRICS = ["logloss", "rps", "mae", "acc"]
rng = np.random.default_rng(0)


def row_losses(probs, y_codes):
    """Per-row version of scores(): each metric is the mean of these."""
    n, k = probs.shape
    onehot = np.eye(k)[y_codes]
    return {
        "logloss": -np.log(np.clip(probs[np.arange(n), y_codes], 1e-12, None)),
        "rps": np.sum((np.cumsum(probs, 1) - np.cumsum(onehot, 1))[:, :-1] ** 2, axis=1) / (k - 1),
        "mae": np.abs(probs @ level_values - level_values[y_codes]),
        "acc": (probs.argmax(1) == y_codes).astype(float),
    }


L = {name: row_losses(P[name], Y) for name in MODELS}

if PLAYER_COL in oof.columns:
    player_id = pd.factorize(oof[PLAYER_COL])[0]
else:
    print(f"'{PLAYER_COL}' not found -> player dependence NOT handled")
    player_id = np.arange(len(oof))
season_id = pd.factorize(oof[SEASON_COL])[0]
row_id = np.arange(len(oof))


def draw_counts(codes):
    """(B, N): how many times each row's cluster was drawn in each replicate."""
    n = codes.max() + 1
    return rng.multinomial(n, np.full(n, 1 / n), size=B_REPS)[:, codes].astype(np.float32)


Wp, Ws, Wr = draw_counts(player_id), draw_counts(season_id), draw_counts(row_id)


def weighted_means(W, loss):
    return (W @ loss) / W.sum(axis=1)


# Same resamples for every model -> paired comparisons
W_main = Wp * Ws
boot = {name: {m: weighted_means(W_main, L[name][m]) for m in METRICS} for name in MODELS}


def summarise(est, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"est": est, "se": draws.std(ddof=1), "ci_lo": lo, "ci_hi": hi}


# 1) Metrics and skill scores per model
rows = []
for name in MODELS:
    for m in METRICS:
        rows.append({"model": name, "metric": m, **summarise(L[name][m].mean(), boot[name][m])})
    if name != "baseline":
        for m in ["logloss", "rps"]:
            est = 1 - L[name][m].mean() / L["baseline"][m].mean()
            draws = 1 - boot[name][m] / boot["baseline"][m]
            rows.append({"model": name, "metric": f"{m}_skill", **summarise(est, draws)})
print(f"\nPlayer x season bootstrap (B = {B_REPS})")
print(pd.DataFrame(rows).round(4).to_string(index=False))

# 2) Paired differences between models (negative = A better, for loss metrics)
pairs = [("random_forest", "ordered_logit"),
         ("random_forest", "multinomial_logit"),
         ("ordered_logit", "multinomial_logit"),
         # tuned vs its own untuned version
         ("ordered_logit_tuned", "ordered_logit"),
         ("multinomial_logit_tuned", "multinomial_logit"),
         ("random_forest_tuned", "random_forest"),
         # tuned vs tuned
         ("random_forest_tuned", "ordered_logit_tuned"),
         ("random_forest_tuned", "multinomial_logit_tuned"),
         ("ordered_logit_tuned", "multinomial_logit_tuned"),
         ("xgboost", "random_forest"),
         ("xgboost_tuned", "random_forest_tuned")]
diff_rows = []
for a, b in pairs:
    for m in ["logloss", "rps", "mae"]:
        d = boot[a][m] - boot[b][m]
        diff_rows.append({"A": a, "B": b, "metric": m,
                          **summarise(L[a][m].mean() - L[b][m].mean(), d),
                          "P(A better)": (d < 0).mean()})
print("\nPaired differences, A - B (lower loss = A better)")
print(pd.DataFrame(diff_rows).round(4).to_string(index=False))

# 3) Diagnostic: how much does each source of dependence matter?
#    'cgm' is the Cameron-Gelbach-Miller combination: var(player) + var(season) - var(row).
diag = []
for name in CAL_MODELS:
    for m in ["logloss", "rps", "mae"]:
        v = {k: weighted_means(W, L[name][m]).var(ddof=1)
             for k, W in {"player": Wp, "season": Ws, "row": Wr}.items()}
        diag.append({"model": name, "metric": m,
                     "se_row": np.sqrt(v["row"]),
                     "se_player": np.sqrt(v["player"]),
                     "se_season": np.sqrt(v["season"]),
                     "se_cgm": np.sqrt(max(v["player"] + v["season"] - v["row"], 0)),
                     "se_pigeonhole": boot[name][m].std(ddof=1)})
print("\nSE under different resampling schemes")
print(pd.DataFrame(diag).round(4).to_string(index=False))


#%% Retrain the random forest on the FULL dataset and save it
import json
import joblib

RF_PATH = {"collapse_years": "../../free_agency_refactor/free_agency/samplers/rf_contract_yrs_remaining",
           "salary_category": "../../free_agency_refactor/free_agency/samplers/rf_salary_category"}[TARGET]

# Tune on the full data with the same inner-CV scheme, then refit on everything
best_params, tune_table = tune_rf(fit_df)
print("\nFull-data tuning results (inner CV)")
print(tune_table.round(4).to_string(index=False) if tune_table is not None else "no inner folds; using RF_PARAMS")
RF_FINAL_PARAMS = {**RF_PARAMS, **best_params}

rf_final = RandomForestClassifier(**RF_FINAL_PARAMS)
rf_final.fit(fit_df[DESIGN_COLS].astype(float).to_numpy(), fit_df["y"].cat.codes.to_numpy())

os.makedirs(os.path.dirname(RF_PATH), exist_ok=True)
joblib.dump(rf_final, RF_PATH)

# Sidecar with what you need to use the model later: feature order and the class -> category mapping
with open(RF_PATH + "_meta.json", "w") as f:
    json.dump({"feature_cols": DESIGN_COLS,
               "class_codes": [int(c) for c in rf_final.classes_],
               "target": TARGET,
               "levels": [l.item() if isinstance(l, np.generic) else l for l in levels],
               "rf_params": RF_FINAL_PARAMS}, f, indent=2)
print(f"Saved random forest ({len(fit_df)} rows) to {RF_PATH}")

# Loading it back later:
#   rf = joblib.load("../../free_agency_refactor/free_agency/samplers/rf_contract_yrs_remaining")
#   probs = rf.predict_proba(prepare_features(X_raw, prep, scale=False))   # free_agency.useful_objects.player_models


#%% Inference-time preprocessing
# Saved next to the random forest, in the same samplers folder.
SAMPLER_DIR = os.path.dirname(RF_PATH)
UNDRAFTED_DRAFT_NUMBER = 61      # draft_number == 61 means undrafted (as in the feature engineering)
NEW_CBA_SEASON = 2016            # new_CBA = season >= 2016 (as in the feature engineering)

# Draft-number and year-of-contract PMFs are fitted in fit_primitives.py; used here only for the demo.
with open("../data/processed/state_space_params.json") as f:
    SSP = json.load(f)
DRAFT_PATH = os.path.join(SAMPLER_DIR, "draft_number_dist.json")
YOC_PATH = os.path.join(SAMPLER_DIR, "year_of_contract_collapse_dist.json")

# ---- Preprocessing parameters (so unseen data is processed exactly like the training data) ----
# Raw input columns, in the order your numpy array must have them. Everything else
# (age_squared, draft_number_squared, undrafted, is_rookie_undrafted, new_CBA) is derived.
RAW_COLS = ["theta_pred", "age", "is_rookie", "missing_lag_vet", "season",
            "year_of_contract_collapse", "draft_number"] + EXTRA_FEATURES
cont_full = fit_df[CONTINUOUS_COLUMNS].astype(float)
prep = {
    "target": TARGET,
    "raw_cols": RAW_COLS,
    "design_cols": DESIGN_COLS,                       # model input order
    "continuous_cols": CONTINUOUS_COLUMNS,
    "mean": cont_full.mean().to_dict(),               # full-data mean / std (ddof=1, like pandas
    "std": cont_full.std().to_dict(),                 # in _prep) for the logit models
    "new_cba_season": NEW_CBA_SEASON,
    "undrafted_draft_number": UNDRAFTED_DRAFT_NUMBER,
    # Rookies (no NBA history) had theta_pred = rookie prior mean a0 + a1*(age-22) in training
    "rookie_prior": {k: SSP[k] for k in ("a0", "a1")},
}
PREP_PATH = os.path.join(SAMPLER_DIR, f"preprocessing_{TARGET}.json")
with open(PREP_PATH, "w") as f:
    json.dump(prep, f, indent=2)
print(f"Saved preprocessing parameters: {PREP_PATH}")


# ---- Consistency check: the numpy path must reproduce the training design matrix exactly ----
X_raw_train = fit_df[RAW_COLS].astype(float).to_numpy()
np.testing.assert_allclose(prepare_features(X_raw_train, prep, scale=False),
                           fit_df[DESIGN_COLS].astype(float).to_numpy())
X_ref, _ = _prep(fit_df, fit_df)                        # what the logit models were trained on
keep = [DESIGN_COLS.index(col) for col in X_ref.columns]
np.testing.assert_allclose(prepare_features(X_raw_train, prep, scale=True)[:, keep],
                           X_ref.to_numpy(), rtol=1e-8)
print("prepare_features reproduces the training design matrix (scaled and unscaled).")

# ---- Example: build a numpy array of unseen rows and get probabilities from the saved forest ----
# theta_pred / age come from the simulation (placeholders drawn from fit_df here); they just
# need the same definition and units as fit_df["theta_pred"] / fit_df["age"].
rng = np.random.default_rng(0)
n_demo = 5
demo_cols = {
    "theta_pred": rng.choice(fit_df["theta_pred"], n_demo),              # <- latent talent theta
    "age": rng.choice(fit_df["age"], n_demo),                            # <- your age sampler
    "is_rookie": np.zeros(n_demo),
    "missing_lag_vet": np.zeros(n_demo),
    "season": np.full(n_demo, 2027),
    "year_of_contract_collapse": sample_pmf(load_pmf(YOC_PATH), n_demo, rng),
    "draft_number": sample_pmf(load_pmf(DRAFT_PATH), n_demo, rng),
}
if "collapse_years" in RAW_COLS:
    demo_cols["collapse_years"] = rng.choice(fit_df["collapse_years"], n_demo)
X_demo = np.column_stack([demo_cols[name] for name in RAW_COLS])
rf_loaded = joblib.load(RF_PATH)
with open(PREP_PATH) as f:
    prep_loaded = json.load(f)
print(rf_loaded.predict_proba(prepare_features(X_demo, prep_loaded, scale=False)).round(3))
