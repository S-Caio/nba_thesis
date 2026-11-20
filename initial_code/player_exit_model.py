#%%
import pandas as pd
import numpy as np
from plotnine import *
import re
from unidecode import unidecode

substitutions = {
    "t.j. leaf" : "tj leaf", 
    "nigel hayes-davis" : "nigel hayes",
    "walt lemon" : "walter lemon",
    "enes freedom" : "enes kanter",
    "a.j. price" : "aj price",
    "a.j. hammons" : "aj hammons",
    "amare stoudemire" : "amar'e stoudemire",
    "nene hilario" : "nene",
    "jose barea" : "jj barea"
}

suffixes = ["Jr.", "Jr", "I", "II", "III", "IV", "jr.", "jr", "i", "ii", "iii", "iv"]

pattern = r"\s+(?:" + "|".join(
    re.escape(s) for s in sorted(suffixes, key=len, reverse=True)
) + r")$"

def normalise_text(s):
    s = unidecode(str(s)).lower().strip()
    s = re.sub(r"[.'’]", "", s)             # t.j. -> tj, o'quinn -> oquinn
    s = re.sub(r"\s+", " ", s)
    s = re.sub(pattern, "", s)              # your suffix regex
    return substitutions.get(s, s)          # keys must now be in cleaned form

#%%

player_exit_table = pd.read_csv("processed_data/player_exit_table.csv")
player_exit_table["season"] = [int(f"{i[0:4]}") for i in player_exit_table["season"]]
player_exit_table["player"] = player_exit_table["Player"].apply(normalise_text)
display(player_exit_table.head(10))

contracts = pd.read_csv("processed_data/contract_data_merged_cleaned.csv")
contracts = contracts[["season", "player", "collapse_years", "salary_category", "is_rookie"]]

print(player_exit_table.columns)
print(contracts.columns)


player_exit_subset = player_exit_table[
    player_exit_table["season"].between(2012, 2017)
]

# Indicator to show which players weren't well merged
merge_check = player_exit_subset.merge(
    contracts,
    left_on=["player", "season"],
    right_on=["player", "season"],
    how="left",
    indicator=True
)

# Keep only players without a matching contract
unmatched_players = merge_check[
    merge_check["_merge"] == "left_only"
]

display(unmatched_players.sample(10))
# display(unmatched_players.tail(10))

print(unmatched_players.groupby("season").count())
print(f"Jump in 2017 season can be attributed to bad record-keeping at sportrac and the introduction of two-way contracts")

qplot(unmatched_players["WOWY RAPM"])

# Since two-way contracts aren't available in the simulation, I won't use them in my fitting of the model. 
# As such, the model will now drop the players that weren't properly matched

#%%
GP_COL = "Games"    # <- set to your games-played column; check with print(player_exit_table.columns)

df = merge_check[merge_check["_merge"] == "both"].copy()

# Inspect duplicates before dropping anything
dup_mask = df.duplicated(["player", "season"], keep=False)
print(f"{dup_mask.sum()} rows involved in {df[dup_mask].groupby(['player', 'season']).ngroups} duplicated player-seasons")
display(df.loc[dup_mask, ["player", "season", "AGE", "WOWY RAPM", GP_COL]]
          .sort_values(["player", "season"]).head(20))

# Keep the row with the most games played (ties: first row, deterministic)
df = (df.sort_values(GP_COL, ascending=False, kind="stable")
        .drop_duplicates(["player", "season"], keep="first")
        .sort_values(["season", "player"])
        .reset_index(drop=True))

assert not df.duplicated(["player", "season"]).any()
print(f"{len(df)} rows after de-duplication")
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

data = df.rename(columns={"WOWY RAPM": "rapm", "AGE": "age"}).copy()
data = data[data["season"] <= LAST_LABELLED_SEASON].copy()
data["age_c"] = data["age"] - 27            # fixed centring constant (no leakage); keeps age / age^2 less collinear
data["age_c2"] = data["age_c"] ** 2
data["is_rookie"] = data["is_rookie"].astype(int)
data[TARGET] = data[TARGET].astype(int)

FEATURES = ["rapm", "age_c", "age_c2", "collapse_years", "is_rookie"]
data = data.dropna(subset=FEATURES + [TARGET])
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
    Xtr, ytr = train[FEATURES], train[TARGET]
    Xte, yte = test[FEATURES], test[TARGET]

    for name, model in make_models(train).items():
        if model is None:
            p = np.full(len(test), ytr.mean())
        else:
            model.fit(Xtr, ytr)
            p = model.predict_proba(Xte)[:, 1]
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

calib = (oof[oof["model"] != "Base rate"]
         .groupby("model").apply(calib_table).reset_index(level=0))

(ggplot(calib, aes("mean_pred", "obs"))
 + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey")
 + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.01, color="grey")
 + geom_line(aes(color="model"))
 + geom_point(aes(color="model", size="n"))
 + facet_wrap("~model")
 + coord_equal(xlim=(0, 1), ylim=(0, 1))
 + labs(x="Mean predicted P(last season)", y="Observed frequency",
        title="Out-of-fold calibration (temporal CV)", size="Players")
 + theme_bw() + theme(legend_position="none", figure_size=(9, 4.5)))

#%%
import os, sys, joblib
sys.path.append("samplers")                       # or make samplers a package with __init__.py
from samplers.create_exit_features import ExitFeatureBuilder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("samplers", exist_ok=True)

# Full labelled dataset: 2012-2016, deduplicated, 2017 excluded (no next season)
raw_cols = ["WOWY RAPM", "AGE", "collapse_years", "is_rookie"]
train_df = df[df["season"] <= 2016].dropna(subset=raw_cols + ["is_player_last_season"])
y = train_df["is_player_last_season"].astype(int)

builder = ExitFeatureBuilder()
X = builder.fit_transform(train_df[raw_cols])

# Same spec as the CV: scaler + effectively unpenalised logistic regression
model = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=1000))
model.fit(X, y)

joblib.dump(model, "samplers/player_exit_model.joblib")
joblib.dump(builder, "samplers/exit_feature_builder.joblib")

# Sanity check: reload and compare predictions; inspect coefficients
m2 = joblib.load("samplers/player_exit_model.joblib")
b2 = joblib.load("samplers/exit_feature_builder.joblib")
p_new = m2.predict_proba(b2.transform(train_df[raw_cols]))[:, 1]
assert np.allclose(p_new, model.predict_proba(X)[:, 1])

print(f"Fitted on {len(train_df)} player-seasons, exit rate {y.mean():.3f}")
print(pd.Series(model[-1].coef_[0], index=builder.FEATURES).round(3))   # standardised-scale coefficients


#%%
# import sys, joblib
# sys.path.append("samplers")
# model = joblib.load("samplers/player_exit_model.joblib")
# builder = joblib.load("samplers/exit_feature_builder.joblib")

# p_exit = model.predict_proba(builder.transform(players_df))[:, 1]