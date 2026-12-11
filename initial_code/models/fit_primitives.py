#%%
# Fits the primitive distributions used to draw new players in the simulation:
#   ratings (KDE, vets and rookies), ages (discretised lognormal, vets and rookies),
#   draft number and year-of-contract (empirical PMFs).
# Reads all_rapm_entries.csv and contract_data_merged_cleaned.csv (see processing/).
import json
import pickle

import numpy as np
import pandas as pd
from plotnine import *
from scipy.stats import skewnorm, gaussian_kde, pearson3

from free_agency.useful_objects.age_distribution import AgeDistribution

SAMPLER_DIR = "../../free_agency_refactor/free_agency/samplers"

df = pd.read_csv("../data/processed/all_rapm_entries.csv")

#%%
# Separate vets from rookies. A rookie season is a player's first season in the data. The data
# start in 2006-07, so everyone already in the league then (Tim Duncan, LeBron James, ...) has
# 2006-07 as their "first season". Dropping 2006-07 AFTER computing first_season removes those
# false rookies: they are never counted as rookies, and their later seasons count as vets.
# Remaining caveat: a veteran who missed all of 2006-07 and returns later is still counted as a rookie.
first_season = df.groupby("Player")["season"].min()
df["first_season"] = df["Player"].map(first_season)
df["is_rookie_season"] = df["season"] == df["first_season"]
df = df[df["season"] != "2006-07"]

vets = df[df["is_rookie_season"] == False].copy()
rookies = df[df["is_rookie_season"] == True].copy()

#%%
# ---------- RATINGS: VETS ----------
p_rapm = (
    ggplot(vets, aes(x = "WOWY RAPM"))
    + geom_histogram()
)

p_rapm.show()

# Fitting and sampling from some distributions to approximate the observed empirical distribution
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
with open(f"{SAMPLER_DIR}/primitives/wowy_rapm_kde_vets.pkl", "wb") as f:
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
).show()

#%%
# ---------- RATINGS: ROOKIES ----------
(
    ggplot(rookies, aes(x = "WOWY RAPM", color = "season"))
    + geom_density()
    + facet_wrap("season")
).show()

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

with open(f"{SAMPLER_DIR}/primitives/wowy_rapm_kde_rookies.pkl", "wb") as f:
    pickle.dump(rookies_kde, f)

#%%
# ---------- AGES ----------
def plot_age_fit(ages, age_dist, title):
    """Empirical age histogram vs draws from the fitted discretised lognormal."""
    samples = age_dist.sample(size=10_000, random_state=42)
    comparison = pd.DataFrame({
        "distribution": ["Discretized Lognormal"] * len(samples) + ["Empirical"] * len(ages),
        "value": np.concatenate([samples, ages]),
    })
    (
        ggplot(comparison, aes(x="value", color="distribution"))
        + geom_histogram(
            aes(y=after_stat("density"), fill="distribution"),
            bins=20,
            alpha=0.25,
            position="identity"
        )
        + labs(title=title, x="Age", y="Density")
        + theme_minimal()
    ).show()


rookie_ages = rookies["AGE"].dropna().to_numpy()
age_dist = AgeDistribution.fit(rookie_ages, min_age=19)
print("Rookies -> mu:", age_dist.mu, "sigma:", age_dist.sigma)
plot_age_fit(rookie_ages, age_dist, "Rookie age distribution comparison")
# Since 2026-12-11 the rookie age sampler is fitted in state_space_re.py on DRAFTED rookies only (the simulation's
# draftees); this fit (every first season, undrafted and returnees included) is kept for comparison, not saved.
# age_dist.save(f"{SAMPLER_DIR}/primitives/rookie_age_distribution.json")

vet_ages = vets["AGE"].to_numpy()
vet_age_distribution = AgeDistribution.fit(vet_ages, min_age=19)
print("Vets -> mu:", vet_age_distribution.mu, "sigma:", vet_age_distribution.sigma)
plot_age_fit(vet_ages, vet_age_distribution, "Veteran age distribution comparison")
vet_age_distribution.save(f"{SAMPLER_DIR}/primitives/vet_age_distribution.json")

#%%
# ---------- DRAFT NUMBER AND YEAR OF CONTRACT (empirical PMFs) ----------
# Draft number includes the undrafted: they are the draft_number == 61 rows. `undrafted` (and
# is_rookie_undrafted) are DERIVED from the sampled draft_number inside prepare_features, so a
# draw can never be "undrafted" with draft_number 5.
UNDRAFTED_DRAFT_NUMBER = 61

contracts = pd.read_csv("../data/processed/contract_data_merged_cleaned.csv")


def _native(v):
    return v.item() if isinstance(v, np.generic) else v


def save_pmf(series, path, **extra):
    """Empirical distribution of a discrete variable: sorted values and their frequencies."""
    pmf = series.value_counts(normalize=True).sort_index()
    payload = {"values": [_native(v) for v in pmf.index],
               "probs": [float(p) for p in pmf.to_numpy()],
               "n_rows": int(len(series)), **extra}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


draft_int = contracts["draft_number"].astype(int)
yoc = contracts["year_of_contract_collapse"]
yoc = yoc.astype(int) if np.all(yoc % 1 == 0) else yoc
save_pmf(draft_int, f"{SAMPLER_DIR}/draft_number_dist.json",
         undrafted_draft_number=UNDRAFTED_DRAFT_NUMBER,
         p_undrafted=float((draft_int == UNDRAFTED_DRAFT_NUMBER).mean()))
save_pmf(yoc, f"{SAMPLER_DIR}/year_of_contract_collapse_dist.json")
print("Saved draft-number and year-of-contract PMFs")
