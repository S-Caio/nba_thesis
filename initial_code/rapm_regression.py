#%%
import pandas as pd
import numpy as np
from plotnine import *
from nba_api.stats.endpoints import leaguedashplayerbiostats

#%%
from unidecode import unidecode
import re

substitutions = {
    "t.j. leaf" : "tj leaf", 
    "nigel hayes-davis" : "nigel hayes",
    "walt lemon" : "walter lemon",
    "enes freedom" : "enes kanter"
}

suffixes = ["Jr.", "Jr", "I", "II", "III", "IV", "jr.", "jr", "i", "ii", "iii", "iv"]

pattern = r"\s+(?:" + "|".join(
    re.escape(s) for s in sorted(suffixes, key=len, reverse=True)
) + r")$"

def normalise_text(s, pattern = pattern, substitutions = substitutions):
    s = unidecode(s)
    s = s.lower().strip()
    s = re.sub(pattern, "", s)

    s = substitutions.get(s, s)
    return s
#%%
seasons_list = [f"{i}-{str(i+1)[2:]}" for i in range(2006, 2018)]

df_list = []
for season in seasons_list:
    # Read RAPM data
    season_table = pd.read_csv(f"rapm_data/darko-wowy-rapm-{season}-season.csv")
    season_table["season"] = season
    season_table["Player"] = [normalise_text(name) for name in season_table["Player"]]

    # Read player bio data
    player_bio = leaguedashplayerbiostats.LeagueDashPlayerBioStats(season=season).get_data_frames()[0]
    player_bio = player_bio[["PLAYER_NAME", "AGE", "DRAFT_NUMBER"]]
    player_bio["PLAYER_NAME"] = [normalise_text(name) for name in player_bio["PLAYER_NAME"]]

    merge_check = season_table.merge(player_bio, how = "outer", left_on="Player", right_on="PLAYER_NAME")
    print(season)
    display(merge_check[merge_check["Player"].isna()])

    merged_table = season_table.merge(player_bio, how = "inner", left_on="Player", right_on="PLAYER_NAME")
    df_list.append(merged_table)

df = pd.concat(df_list)
display(df)
df.to_csv("processed_data/all_rapm_entries.csv", index = False)

#%%
# Making feature to separate vets from rookies
first_season = df.groupby("Player")["season"].min()
df["first_season"] = df["Player"].map(first_season)
df["is_rookie_season"] = df["season"] == df["first_season"]
df = df[df["season"] != "2006-07"]

vets = df[df["is_rookie_season"] == False].copy()
rookies = df[df["is_rookie_season"] == True].copy()

#%%
from scipy.stats import skewnorm, gaussian_kde, pearson3
import pickle

p_rapm = (
    ggplot(vets, aes(x = "WOWY RAPM"))
    + geom_histogram()
)

p_rapm.show()

# Fitting and smapling from some distributions to approximate the observed empirical distribution
data = np.asarray(vets["WOWY RAPM"].values)
a, loc, scale = skewnorm.fit(data)

print(f"a={a:.3f}, loc={loc:.3f}, scale={scale:.3f}")

# Sample skewnorm
rng = np.random.default_rng(45123)
samples_skewnorm = skewnorm.rvs(
    a, loc=loc, scale=scale,
    size=10_000, random_state=rng
)

# Sample KDE
kde = gaussian_kde(data)
samples_kde = kde.resample(10_000).ravel()
with open("samplers/primitives/wowy_rapm_kde_vets.pkl", "wb") as f:
    pickle.dump(kde, f)

# Sample pearson 3
params_p3 = pearson3.fit(data)
samples_p3 = pearson3.rvs(*params_p3, size=10_000)
#%%
comparison = pd.DataFrame({
    "distribution" : ["Skew Normal"] * 10_000 + ["KDE"] * 10_000 + ["Pearson 3"] * 10_000 + ["Empirical"] * len(data),
    "value" : np.concat([samples_skewnorm, samples_kde, samples_p3, data]),
})

(
    ggplot(comparison, aes(x = "value", color = "distribution"))
    + geom_density()
)

#%%
# Now for rookies
(
    ggplot(rookies, aes(x = "WOWY RAPM", color = "season"))
    + geom_density()
    + facet_wrap("season")
)

rapm_rookies = np.asarray(rookies["WOWY RAPM"])
rookies_kde = gaussian_kde(rapm_rookies)
samples_rookies = rookies_kde.resample(10_000).ravel()

comparison = pd.DataFrame({
    "distribution" :["KDE"] * 10_000 + ["Empirical"] * len(rapm_rookies),
    "value" : np.concat([samples_rookies, rapm_rookies]),
})

p_rookies = (
    ggplot(comparison, aes(x = "value", color = "distribution"))
    + geom_density()
)
p_rookies.show()

with open("samplers/primitives/wowy_rapm_kde_rookies.pkl", "wb") as f:
    pickle.dump(rookies_kde, f) 

#%%
from scipy.stats import poisson
from scipy.stats import lognorm
from scipy.optimize import minimize
from plotnine import after_stat

age_plot_rookies = (
    ggplot(rookies, aes(x = "AGE"))
    + geom_histogram()
)

age_plot_rookies.show()

ages, counts = np.unique(rookies["AGE"], return_counts = True)
print(ages, counts)
counts / np.sum(counts)
data = rookies["AGE"].dropna().to_numpy()
data = data[data >= 19]

if len(data) == 0:
    raise ValueError("No rookie ages >= 19 found. Check rookies['AGE'].")

if not np.all(data == np.round(data)):
    raise ValueError("AGE contains non-integer values. Check the data.")

data = data.astype(int)

min_age = 19
max_age = data.max()
ages = np.arange(min_age, max_age + 1)

# 2. Fit the discretized, left-truncated lognormal
def neg_log_likelihood(params):
    mu, log_sigma = params
    sigma = np.exp(log_sigma)

    if not np.isfinite(sigma) or sigma <= 0:
        return np.inf

    upper = lognorm.cdf(
        data + 0.5, s=sigma, scale=np.exp(mu)
    )
    lower = lognorm.cdf(
        data - 0.5, s=sigma, scale=np.exp(mu)
    )

    truncation_prob = lognorm.sf(
        min_age - 0.5, s=sigma, scale=np.exp(mu)
    )

    obs_probs = (upper - lower) / truncation_prob

    if (
        truncation_prob <= 0
        or np.any(obs_probs <= 0)
        or not np.all(np.isfinite(obs_probs))
    ):
        return np.inf

    return -np.sum(np.log(obs_probs))


initial = [
    np.log(data).mean(),
    np.log(np.log(data).std())
]

result = minimize(
    neg_log_likelihood, initial, method="Nelder-Mead"
)

if not result.success:
    print("Optimizer warning:", result.message)

mu_hat, log_sigma_hat = result.x
sigma_hat = np.exp(log_sigma_hat)

print(f"mu: {mu_hat:.4f}")
print(f"sigma: {sigma_hat:.4f}")

# 3. Calculate probabilities for integer ages
p = (
    lognorm.cdf(ages + 0.5, s=sigma_hat, scale=np.exp(mu_hat))
    - lognorm.cdf(ages - 0.5, s=sigma_hat, scale=np.exp(mu_hat))
)

p /= lognorm.sf(
    min_age - 0.5, s=sigma_hat, scale=np.exp(mu_hat)
)

# Include the probability tail above the maximum observed age
# by extending the grid beyond the observed maximum.
tail_ages = np.arange(max_age + 1, max_age + 101)
all_ages = np.concatenate([ages, tail_ages])

p_all = (
    lognorm.cdf(all_ages + 0.5, s=sigma_hat, scale=np.exp(mu_hat))
    - lognorm.cdf(all_ages - 0.5, s=sigma_hat, scale=np.exp(mu_hat))
)

p_all /= lognorm.sf(
    min_age - 0.5, s=sigma_hat, scale=np.exp(mu_hat)
)

# Normalize for numerical precision
p_all /= p_all.sum()

print("Probability sum:", p_all.sum())

# 4. Sample and compare
rng = np.random.default_rng(42)

samples_lognorm = rng.choice(
    all_ages, size=10_000, p=p_all
)

comparison = pd.DataFrame({
    "distribution": (
        ["Discretized Lognormal"] * len(samples_lognorm)
        + ["Empirical"] * len(data)
    ),
    "value": np.concatenate([samples_lognorm, data]),
})

(
    ggplot(comparison, aes(x="value", color="distribution"))
    + geom_histogram(
        aes(y=after_stat("density"), fill="distribution"),
        bins=20,
        alpha=0.25,
        position="identity"
    )
    + labs(
        title="Rookie age distribution comparison",
        x="Age",
        y="Density"
    )
    + theme_minimal()
).show()

(
    ggplot(comparison, aes(x="value"))
    + geom_histogram(
        aes(y=after_stat("density")),
        data=comparison[comparison["distribution"] == "Empirical"],
        bins=15,
        fill="steelblue",
        alpha=0.4
    )
    + geom_density(
        data=comparison[
            comparison["distribution"] == "Discretized Lognormal"
        ],
        color="red"
    )
    + labs(
        title="Rookie ages: empirical histogram vs fitted distribution",
        x="Age",
        y="Density"
    )
    + theme_minimal()
).show()


#%%
from pathlib import Path
import json


class AgeDistribution:
    def __init__(self, mu, sigma, min_age=19):
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.min_age = int(min_age)

        if self.sigma <= 0:
            raise ValueError("sigma must be positive")

    @classmethod
    def fit(cls, data, min_age=19):
        data = np.asarray(data, dtype=float)
        data = data[np.isfinite(data)]

        if len(data) == 0:
            raise ValueError("No valid ages provided")
        if np.any(data < min_age):
            raise ValueError(f"All ages must be >= {min_age}")
        if np.any(data != np.round(data)):
            raise ValueError("Ages must be integers")

        data = data.astype(int)

        def neg_log_likelihood(params):
            mu, log_sigma = params
            sigma = np.exp(log_sigma)

            # Probability mass for each observed integer age
            upper = lognorm.cdf(
                data + 0.5, s=sigma, scale=np.exp(mu)
            )
            lower = lognorm.cdf(
                data - 0.5, s=sigma, scale=np.exp(mu)
            )

            # Condition on ages being >= min_age
            truncation_prob = lognorm.sf(
                min_age - 0.5,
                s=sigma,
                scale=np.exp(mu)
            )

            probs = (upper - lower) / truncation_prob

            if (
                truncation_prob <= 0
                or np.any(probs <= 0)
                or not np.all(np.isfinite(probs))
            ):
                return np.inf

            return -np.log(probs).sum()

        initial = [
            np.log(data).mean(),
            np.log(max(np.log(data).std(), 1e-3))
        ]

        result = minimize(
            neg_log_likelihood,
            initial,
            method="Nelder-Mead"
        )

        if not result.success:
            raise RuntimeError(
                f"Fit failed: {result.message}"
            )

        mu, log_sigma = result.x
        return cls(mu, np.exp(log_sigma), min_age)

    def sample(self, size=1, random_state=None):
        """Sample integer ages, including unseen ages."""
        rng = np.random.default_rng(random_state)

        # Sample from the continuous log-normal truncated at
        # min_age - 0.5, then round to the nearest integer.
        cutoff = self.min_age - 0.5

        survival_at_cutoff = lognorm.sf(
            cutoff,
            s=self.sigma,
            scale=np.exp(self.mu)
        )

        u = rng.random(size)
        x = lognorm.isf(
            survival_at_cutoff * (1 - u),
            s=self.sigma,
            scale=np.exp(self.mu)
        )

        return np.floor(x + 0.5).astype(int)

    def pmf(self, ages):
        """Return probabilities for specified integer ages."""
        ages = np.asarray(ages)
        probs = np.zeros(ages.shape, dtype=float)
        valid = ages >= self.min_age

        upper = lognorm.cdf(
            ages[valid] + 0.5,
            s=self.sigma,
            scale=np.exp(self.mu)
        )
        lower = lognorm.cdf(
            ages[valid] - 0.5,
            s=self.sigma,
            scale=np.exp(self.mu)
        )

        denominator = lognorm.sf(
            self.min_age - 0.5,
            s=self.sigma,
            scale=np.exp(self.mu)
        )

        probs[valid] = (upper - lower) / denominator
        return probs

    def save(self, path="rookie_age_distribution.json"):
        with open(path, "w") as f:
            json.dump({
                "mu": self.mu,
                "sigma": self.sigma,
                "min_age": self.min_age
            }, f, indent=2)

    @classmethod
    def load(cls, path="rookie_age_distribution.json"):
        with open(path) as f:
            params = json.load(f)

        return cls(**params)

# Fit using your observed rookie ages
age_dist = AgeDistribution.fit(
    rookies["AGE"].dropna().to_numpy(),
    min_age=19
)

print("mu:", age_dist.mu)
print("sigma:", age_dist.sigma)

# Save the fitted model
age_dist.save("samplers/primitives/rookie_age_distribution.json")

# Reopen it later, without fitting again
age_dist = AgeDistribution.load(
    "samplers/primitives/rookie_age_distribution.json"
)

# Sample 10,000 rookie ages
samples = age_dist.sample(
    size=10_000,
    random_state=42
)

print(samples[:20])

# print("Saving as a pickle")
# with open("samplers/rookies_age_sampler.pkl", "wb") as f:
#     pickle.dump(age_dist, f) 
#     print("Saved successfully!")

#%%
qplot(vets["AGE"])
vet_age_distribution = AgeDistribution.fit(vets["AGE"].to_numpy(),
min_age = 19)

age_samp_vet = vet_age_distribution.sample(10_000)

comparison = pd.DataFrame({
    "distribution": (
        ["Discretized Lognormal"] * len(age_samp_vet)
        + ["Empirical"] * len(vets["AGE"])
    ),
    "value": np.concatenate([age_samp_vet, vets["AGE"]]),
})

(
    ggplot(comparison, aes(x="value", color="distribution"))
    + geom_histogram(
        aes(y=after_stat("density"), fill="distribution"),
        bins=20,
        alpha=0.25,
        position="identity"
    )
    + labs(
        title="Rookie age distribution comparison",
        x="Age",
        y="Density"
    )
    + theme_minimal()
).show()

vet_age_distribution.save("samplers/primitives/league_age_distribution.json")

# with open("samplers/all_league_age_sampler.pkl", "wb") as f:
#     pickle.dump(vet_age_distribution, f) 
#     print("Saved sampler successfully!")
#%%
# Regression part

lag_tables = []

for season_id, season in enumerate(seasons_list):
    print(season)
    if season_id == len(seasons_list) - 1:
        break

    next_season_id = season_id + 1
    next_season = seasons_list[next_season_id]

    # season_df = df.groupby(["season",, "Player"])[["WOWY_RAPM", "AGE"]].mean()

    season_df = df[df["season"] == season]
    next_season_df = df[df["season"] == next_season][["Player", "AGE", "WOWY RAPM"]]
    next_season_df.columns = ["Player", "age_next_season", "rapm_next"]

    time_df = season_df.merge(next_season_df, on = "Player")
    display(time_df)

    previous_season_id = season_id - 1
    if previous_season_id < 0:
        print(f"Must skip season {season}")
        continue
    previous_season = seasons_list[previous_season_id]

    prev_seas_df = df[df["season"] == previous_season][["Player", "WOWY RAPM"]]
    prev_seas_df.columns = ["Player", "rapm_lag2"]
    time_df = time_df.merge(prev_seas_df, on = "Player", how = "left")
    print("Final time df")
    display(time_df[pd.isna(time_df["rapm_lag2"])].head(10))

    data = pd.DataFrame({
        "season" : season,
        "season_afterwards" : next_season,
        "player" : time_df["Player"],
        "rapm_lag" : time_df["WOWY RAPM"],
        "rapm_lag2" : time_df["rapm_lag2"],
        "age_next" : time_df["age_next_season"],
        "rapm_next" : time_df["rapm_next"],
        "draft_position" : time_df["DRAFT_NUMBER"],
        "possessions" : time_df["Possessions"]
    })

    lag_tables.append(data)

lag_df = pd.concat(lag_tables)
lag_df["age_next"] = lag_df["age_next"].astype(str)
lag_df = lag_df[~(pd.isna(lag_df["rapm_next"]))]
lag_df = lag_df[~(pd.isna(lag_df["rapm_lag"]))]
display(lag_df)

print("Entries with no rapm_lag or rapm_next (should be empty):")
display(lag_df[(pd.isna(lag_df["rapm_lag"])) | pd.isna(lag_df["rapm_next"])])

print("Entries with NaN in rapm_lag2")
display(lag_df[(pd.isna(lag_df["rapm_lag2"]))])

lag_df["missing_lag2"] = np.where(pd.isna(lag_df["rapm_lag2"]) == True, 1, 0)

display(lag_df.head(10))

duplicates = (
    df.groupby(["season", "Player"])
      .filter(lambda x: len(x) > 1)
      .sort_values(["season", "Player"])
)

# print(duplicates[["season", "Player", "WOWY RAPM"]])
lag_df = lag_df.drop_duplicates(subset=["season", "player"], keep="last")

lag_df.to_csv("processed_data/lagged_ratings.csv", index = False)


#%%
print(lag_df.index.is_unique, len(lag_df))   # I expect False

df_dropped = (lag_df
      .dropna(subset=["rapm_next", "rapm_lag", "age_next", "player", "season_afterwards"])
      .reset_index(drop=True))               # key step

# md = smf.mixedlm(
#     "rapm_next ~ rapm_lag + age_next + C(age_next)",
#     data=df_dropped,
#     groups=np.ones(len(df)),
#     re_formula="0",
#     vc_formula={"player": "0 + C(player)", "season": "0 + C(season_afterwards)"},
# )

# mdf = md.fit()
# print(mdf.summary())
#%%
import statsmodels.formula.api as smf 
lag_df["age_next"] = lag_df["age_next"].astype(float)
lag_df["age_squared"] = lag_df["age_next"] ** 2

lag_df["undrafted"] = np.where(lag_df["draft_position"] == "Undrafted", 1, 0)
lag_df["draft_position"] = np.where(lag_df["draft_position"] == "Undrafted", 61, lag_df["draft_position"])
lag_df["draft_position"] = lag_df["draft_position"].fillna(61)
lag_df["draft_position"] = lag_df["draft_position"].astype(int)
lag_df["draft_position_squared"] = lag_df["draft_position"] ** 2

# lag_df[pd.isna(lag_df["draft_position"])]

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
#%%
import sys, joblib
sys.path.append("samplers")
from samplers.rapm_model import NextSeasonRAPMModel

lag_fit = lag_df.reset_index(drop=True)
rapm_model = NextSeasonRAPMModel.fit(lag_fit)
joblib.dump(rapm_model, "samplers/next_season_rapm_model.joblib")

# Sanity check: reload, compare with the in-notebook OLS fit
m2 = joblib.load("samplers/next_season_rapm_model.joblib")
cols = ["rapm_lag", "age_next", "draft_position"]
ref = smf.ols(NextSeasonRAPMModel.FORMULA, data=NextSeasonRAPMModel._clean(lag_fit)).fit()
assert np.allclose(m2.predict(lag_fit[cols]), ref.predict(NextSeasonRAPMModel._clean(lag_fit)))

print(f"Residual SD: {m2.sigma:.3f}")
print(m2.results.params.round(4))

#%%
###### USAGE IN SIMULATION
import sys, joblib
sys.path.append("samplers")
rapm_model = joblib.load("samplers/next_season_rapm_model.joblib")

mu = rapm_model.predict(players_df)            # expected next RAPM
rapm_next = rapm_model.sample(players_df, random_state=1)   # with noise
#%%
# md = smf.mixedlm("rapm_next ~ rapm_lag + C(age_next)", data = lag_df, groups = "player")
# md = smf.mixedlm("rapm_next ~ rapm_lag", data = df_dropped, groups = "age_next")
# md = smf.ols("rapm_next ~ rapm_lag + C(age_next)", data = lag_df)


# md = smf.mixedlm(
#     "rapm_next ~ rapm_lag + age_next + C(age_next)",
#     data=df,
#     groups=np.ones(len(df)),
#     vc_formula={"player": "0 + C(player)", "season": "0 + C(season_afterwards)"},
# )


mdf = md.fit()
print(mdf.summary())

print("AIC:", mdf.aic)
print("BIC:", mdf.bic)
print("Log-likelihood:", mdf.llf)

#%%
# For age fixed effects

# age_df = pd.DataFrame(mdf.params, columns = ["value"]).reset_index()

# age_df = age_df[age_df["index"].str.contains("age")]
# age_df["age"] = np.arange(21, 44)
# age_df

# (
#     ggplot(age_df, aes(x = "age", y = "value"))
#     + geom_point()
#     + geom_smooth()
# )
#%%
# Variance of the fixed-effect predictions
fixed_pred = mdf.model.exog @ mdf.fe_params.to_numpy()
var_fixed = np.var(fixed_pred)

# Random-intercept variance
var_random = float(mdf.cov_re.iloc[0, 0])

# Residual variance
var_residual = mdf.scale

# Marginal R²: fixed effects only
r2_marginal = var_fixed / (
    var_fixed + var_random + var_residual
)

# Conditional R²: fixed + random effects
r2_conditional = (
    var_fixed + var_random
) / (
    var_fixed + var_random + var_residual
)

print("Marginal R²:", r2_marginal)
print("Conditional R²:", r2_conditional)

#%%
# Overall fixed intercept
beta_0 = mdf.fe_params["Intercept"]

# Random intercept deviations for each group
random_intercepts = mdf.random_effects

age_intercepts = pd.DataFrame({
    "age_next": list(random_intercepts.keys()),
    "random_effect": [
        float(re.iloc[0])
        for re in random_intercepts.values()
    ]
})

age_intercepts["intercept"] = (
    beta_0 + age_intercepts["random_effect"]
)

display(age_intercepts.sort_values("age_next"))
# display(age_intercepts[age_intercepts["age_next"] == "kevin durant"])

#%%
age_intercepts["age_next"] = age_intercepts["age_next"].astype(float)
(
    ggplot(age_intercepts, aes(x = "age_next", y = "random_effect"))
    + geom_point()
    + geom_hline(yintercept = 0)
    + geom_smooth()
)


#%%
# Now I will look at probability to exit the league
last_season = df.groupby("Player")["season"].max()

df["is_player_last_season"] = (
    df["season"].eq(df["Player"].map(last_season))
    & df["season"].ne("2017-18") # Sample stops here so we can't assume all players retired
)

df["is_player_last_season"] = df["is_player_last_season"].astype(int)
df = df.loc[:, ["Player", "WOWY RAPM", "season", "Games", "AGE", "is_player_last_season"]]

df.to_csv("processed_data/player_exit_table.csv", index = False)