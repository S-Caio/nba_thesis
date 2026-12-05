#%%
# Joint vs sequential model for a contract: years left (collapse_years) and salary bucket (salary_category).
#   sequential: P(years) * P(salary | years)    (two classifiers; the salary one gets years as an input)
#   joint:      one classifier over the 40 (years, salary) pairs
# Both are exact factorisations of the same joint distribution (chain rule), so neither is an approximation;
# they differ only in how flexibly each piece is parametrised. The comparison is purely predictive:
# joint log loss, plus log loss and RPS on each margin.
# Same data, features and forward-chaining CV as contract_regression.py (talent input: theta_pred).
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from plotnine import (ggplot, aes, geom_abline, geom_point, facet_wrap, labs, theme_bw, theme)

fit_df = pd.read_csv("../data/processed/contract_data_merged_cleaned.csv")

# Feature engineering: as in contract_regression.py
fit_df["age_squared"] = fit_df["age"] ** 2
fit_df["draft_number_squared"] = fit_df["draft_number"] ** 2
fit_df["new_CBA"] = np.where(fit_df["season"] >= 2016, 1, 0)
fit_df["undrafted"] = np.where(fit_df["draft_number"] == 61, 1, 0)
fit_df["is_rookie_undrafted"] = fit_df["is_rookie"] * fit_df["undrafted"]

FEATURES = ["theta_pred", "age", "age_squared", "is_rookie", "missing_lag_vet", "new_CBA",
            "year_of_contract_collapse", "draft_number", "draft_number_squared", "undrafted", "is_rookie_undrafted"]
CONTINUOUS = ["theta_pred", "age", "age_squared", "year_of_contract_collapse", "draft_number",
              "draft_number_squared", "collapse_years"]

YEARS = np.sort(fit_df["collapse_years"].unique())
SALARIES = np.sort(fit_df["salary_category"].unique())
NY, NS = len(YEARS), len(SALARIES)
fit_df["yi"] = np.searchsorted(YEARS, fit_df["collapse_years"])
fit_df["si"] = np.searchsorted(SALARIES, fit_df["salary_category"])
fit_df["pair"] = fit_df["yi"] * NS + fit_df["si"]
print(f"{len(fit_df)} contracts, {NY} year levels x {NS} salary levels; "
      f"pairs observed: {fit_df['pair'].nunique()} of {NY * NS}")

MIN_TRAIN_SEASONS = 5      # forward CV: first test season has 5 earlier seasons (as in contract_regression.py)
N_INNER = 3                # inner forward folds for tuning: the last 3 training seasons
MIN_INNER_TRAIN_SEASONS = 2

#%% Models
# One hyperparameter tuned per family, by inner forward CV on log loss. Grids follow contract_regression.py.
XGB_BASE = dict(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                tree_method="hist", n_jobs=8, random_state=0)
GRIDS = {"multinomial": {"alpha": [1, 10, 100]},
         "random_forest": {"min_samples_leaf": [5, 10, 20, 40]},
         "xgboost": {"max_depth": [2, 3, 4]}}


def design(train, test, cols):
    """Standardise continuous columns with TRAIN statistics; drop columns constant in train."""
    Xtr, Xte = train[cols].astype(float).copy(), test[cols].astype(float).copy()
    keep = Xtr.columns[Xtr.nunique() > 1]
    Xtr, Xte = Xtr[keep], Xte[keep]
    c = [col for col in CONTINUOUS if col in keep]
    mu, sd = Xtr[c].mean(), Xtr[c].std()
    Xtr[c], Xte[c] = (Xtr[c] - mu) / sd, (Xte[c] - mu) / sd
    return Xtr, Xte


def fit_proba(family, params, train, test, cols, target, K):
    """(n_test, K) class probabilities; classes absent from the training fold get probability 0."""
    Xtr, Xte = design(train, test, cols)
    y = train[target].to_numpy()
    classes = np.unique(y)
    if family == "multinomial":
        clf = LogisticRegression(C=1.0 / params["alpha"], max_iter=5000)
    elif family == "random_forest":
        clf = RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=0, **params)
    else:
        clf = XGBClassifier(**XGB_BASE, **params)
    clf.fit(Xtr, np.searchsorted(classes, y))
    out = np.zeros((len(test), K))
    out[:, classes] = clf.predict_proba(Xte)
    return out


def logloss(probs, y):
    return -np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)))


def tune(family, train, cols, target, K):
    seasons = train["season"].to_numpy()
    uniq = np.sort(np.unique(seasons))
    splits = [(seasons < v, seasons == v) for v in uniq[-N_INNER:] if (uniq < v).sum() >= MIN_INNER_TRAIN_SEASONS]
    grid = GRIDS[family]
    best, best_score = None, np.inf
    for vals in itertools.product(*grid.values()):
        params = dict(zip(grid, vals))
        score = np.mean([logloss(fit_proba(family, params, train[tr], train[va], cols, target, K),
                                 train.loc[va, target].to_numpy()) for tr, va in splits])
        if score < best_score:
            best, best_score = params, score
    return best


def predict_joint(family, train, test):
    """Joint approach: (n, NY, NS) probabilities from one classifier over the pairs."""
    params = tune(family, train, FEATURES, "pair", NY * NS)
    return fit_proba(family, params, train, test, FEATURES, "pair", NY * NS).reshape(-1, NY, NS), params


def predict_sequential(family, train, test):
    """Sequential approach: P(years) * P(salary | years), the salary model evaluated at every years value."""
    p_years = tune(family, train, FEATURES, "yi", NY)
    p_sal = tune(family, train, FEATURES + ["collapse_years"], "si", NS)
    py = fit_proba(family, p_years, train, test, FEATURES, "yi", NY)
    J = np.zeros((len(test), NY, NS))
    for j, yv in enumerate(YEARS):
        J[:, j, :] = py[:, [j]] * fit_proba(family, p_sal, train, test.assign(collapse_years=yv),
                                            FEATURES + ["collapse_years"], "si", NS)
    return J, {"years": p_years, "salary": p_sal}


def predict_baseline(train, test):
    freq = np.bincount(train["pair"], minlength=NY * NS) / len(train)
    return np.tile(freq.reshape(NY, NS), (len(test), 1, 1)), {}


#%% Row-level losses from a joint probability array J (n, NY, NS)
def rps(probs, y):
    k = probs.shape[1]
    return np.sum((np.cumsum(probs, 1) - np.cumsum(np.eye(k)[y], 1))[:, :-1] ** 2, axis=1) / (k - 1)


def row_losses(J, yi, si):
    n = np.arange(len(yi))
    Py, Ps = J.sum(2), J.sum(1)
    return {"joint_logloss": -np.log(np.clip(J[n, yi, si], 1e-12, None)),
            "years_logloss": -np.log(np.clip(Py[n, yi], 1e-12, None)),
            "salary_logloss": -np.log(np.clip(Ps[n, si], 1e-12, None)),
            "years_rps": rps(Py, yi),
            "salary_rps": rps(Ps, si)}


#%% Forward-chaining out-of-fold evaluation
APPROACHES = {f"{fam} {how}": (lambda tr, te, fam=fam, fn=fn: fn(fam, tr, te))
              for fam in GRIDS for how, fn in [("joint", predict_joint), ("sequential", predict_sequential)]}
APPROACHES["baseline"] = predict_baseline

seasons = sorted(fit_df["season"].unique())
J_oof = {name: [] for name in APPROACHES}
test_idx, chosen = [], []
for i, s in enumerate(seasons):
    if i < MIN_TRAIN_SEASONS:
        continue
    train, test = fit_df[fit_df["season"] < s], fit_df[fit_df["season"] == s]
    test_idx.append(test.index)
    for name, fn in APPROACHES.items():
        J, params = fn(train, test)
        J_oof[name].append(J)
        chosen.append({"test_season": s, "approach": name, "params": params})
    print(f"test season {s} done")

oof = fit_df.loc[np.concatenate(test_idx)].reset_index(drop=True)
yi, si = oof["yi"].to_numpy(), oof["si"].to_numpy()
J_oof = {name: np.concatenate(chunks) for name, chunks in J_oof.items()}
L = {name: row_losses(J, yi, si) for name, J in J_oof.items()}
METRICS = list(next(iter(L.values())))

print("\nHyperparameters chosen by inner CV")
print(pd.DataFrame(chosen).to_string(index=False))

summary = pd.DataFrame({name: {m: v.mean() for m, v in losses.items()} for name, losses in L.items()}).T
print(f"\nPooled out-of-fold results ({len(oof)} contracts, test seasons {sorted(oof['season'].unique())})")
print(summary.sort_values("joint_logloss").round(4).to_string())

#%% Player x season bootstrap of paired differences (as in contract_regression.py)
B_REPS = 2000
rng = np.random.default_rng(0)


def draw_counts(codes):
    n = codes.max() + 1
    return rng.multinomial(n, np.full(n, 1 / n), size=B_REPS)[:, codes].astype(np.float32)


W = draw_counts(pd.factorize(oof["player"])[0]) * draw_counts(pd.factorize(oof["season"])[0])
boot = {name: {m: (W @ v) / W.sum(1) for m, v in losses.items()} for name, losses in L.items()}

pairs = [(f"{fam} joint", f"{fam} sequential") for fam in GRIDS]
best_joint = summary.filter(like="joint", axis=0)["joint_logloss"].idxmin()
best_seq = summary.filter(like="sequential", axis=0)["joint_logloss"].idxmin()
if (best_joint, best_seq) not in pairs:
    pairs.append((best_joint, best_seq))
rows = []
for a, b in pairs:
    for m in METRICS:
        d = boot[a][m] - boot[b][m]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"A": a, "B": b, "metric": m, "diff": L[a][m].mean() - L[b][m].mean(),
                     "se": d.std(ddof=1), "ci_lo": lo, "ci_hi": hi, "P(A better)": (d < 0).mean()})
print("\nPaired differences, A - B (negative = A better)")
print(pd.DataFrame(rows).round(4).to_string(index=False))

#%% Calibration of the 40 cells: mean predicted vs observed frequency of each (years, salary) pair
PLOT_DIR = "../results/contract_calibration/joint"
os.makedirs(PLOT_DIR, exist_ok=True)
obs = np.bincount(oof["pair"], minlength=NY * NS) / len(oof)
cells = pd.concat([pd.DataFrame({"approach": name, "family": name.split(" ")[0],
                                 "how": name.split(" ")[-1] if name != "baseline" else "baseline",
                                 "pred": J.mean(0).ravel(), "obs": obs})
                   for name, J in J_oof.items() if name != "baseline"], ignore_index=True)
cell_plot = (
    ggplot(cells, aes("pred", "obs", color="how"))
    + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey")
    + geom_point(alpha=0.7)
    + facet_wrap("~family")
    + labs(x="Mean predicted frequency of the (years, salary) pair", y="Observed frequency", color="",
           title="Out-of-fold calibration of the 40 contract cells")
    + theme_bw() + theme(figure_size=(11, 4))
)
for ext in ("png", "pdf"):
    cell_plot.save(os.path.join(PLOT_DIR, f"cell_calibration.{ext}"), dpi=150, verbose=False)
summary.to_csv(os.path.join(PLOT_DIR, "joint_vs_sequential_metrics.csv"))
