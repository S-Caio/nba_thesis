#%%
# State-space talent model used by the simulation. Since 2026-12-13 (user decision, STATE_SPACE_RECORD section 18):
# MODEL B = the RAPM-only model of state_space_rating.py with separate entry priors for drafted rookies and undrafted
# entrants, and NO player random effect (sigma_mu^2 = 0). Model C (B + random effect mu_i, adopted 2026-12-11,
# record section 15) was dropped; its exports are backed up as *_model_c_backup.*. This script fits B and writes the
# exports (theta_filtered.csv, state_space_params.json, the entry-age samplers). state_space_rating.py keeps the
# benchmarks and checks of the pooled-prior model A; its export section is switched off.
#
#   theta_{t+1} = c + rho*theta_t + (1-rho)*mu_i + b1(age-27) + b2(age-27)^2 + w,   w ~ N(0, tau2)
#   RAPM_t = s*theta_t + s*u,  s = poss/(poss+k),  u ~ N(0, sigma2/poss)
#   Entry: theta_0 = m_g(age) + mu_i + x_0,  x_0 ~ N(0, P_g),  mu_i ~ N(0, smu2), by group g:
#     drafted rookie    (draft_year >= 2006)                   m = a0 + a1(age-22),  P = Pr
#     undrafted entrant (undrafted, first seen after 2006-07)  m = u0 + u1(age-22),  P = Pu
#     others (in the league in 2006-07, or drafted before 2006 and first seen later)   m = mv, P = Pv
# MU SWITCHED OFF: the exported fit has smu2 = 0, so mu_i = 0 and the (theta, mu) filter below is exactly the scalar
# filter of model B (P12 = P22 = 0). The mu code is kept, not deleted, because the simulation's talent model
# (free_agency/useful_objects/talent_model.py) carries the same (theta, mu) belief and reduces to B the same way.
# Why mu_i was dropped (record sections 11, 15): weakly identified (flat profile for smu2 in 1-3), Pu at its boundary
# under C, and it changes no output that matters (star persistence, game test, lag correlations).
#
# HEURISTIC (rookie flag, as before): undrafted players first seen after 2006-07 count as entrants; some of them
#   are returnees.
#
# Run from initial_code/models/: python state_space_re.py   (about 2 minutes)
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy import stats
from statsmodels.tools.numdiff import approx_hess3

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "free_agency_refactor"))
from free_agency.useful_objects.age_distribution import AgeDistribution

PROCESSED = Path("../data/processed")
SAMPLERS = Path("../../free_agency_refactor/free_agency/samplers")

df = pd.read_csv(PROCESSED / "own_rapm_entries.csv")
SEASONS = sorted(df["season"].unique())
SEASONS_EXT = SEASONS + ["2018-19"]          # one season with no data: beliefs entering 2018-19 (contracts)
df["t"] = df["season"].map({s: i for i, s in enumerate(SEASONS)})
df["draft_year"] = pd.to_numeric(df["draft_year"], errors="coerce")
players = np.sort(df["player_id"].unique())
N, T = len(players), len(SEASONS_EXT)
col = df["player_id"].map({p: i for i, p in enumerate(players)}).to_numpy()
Y, POSS = np.full((T, N), np.nan), np.full((T, N), np.nan)
Y[df["t"], col], POSS[df["t"], col] = df["rapm"], df["possessions"]
first = df.sort_values("t").groupby("player_id").first().loc[players]
FIRST_T = first["t"].to_numpy()
AGE = first["age"].to_numpy()[None, :] + (np.arange(T)[:, None] - FIRST_T[None, :])
drafted = first["draft_year"].notna().to_numpy()
DR = drafted & (first["draft_year"].to_numpy() >= 2006)          # drafted rookies
UD = ~drafted & (FIRST_T > 0)                                     # undrafted entrants
print(f"{N} players: drafted rookies {DR.sum()}, undrafted entrants {UD.sum()}, others {(~DR & ~UD).sum()}")

BASE = ["c", "rho", "b1", "b2", "log_tau2", "log_sigma2", "log_k", "a0", "a1", "log_Pr", "mv", "log_Pv",
        "u0", "u1", "log_Pu"]
NAMES = BASE + ["log_smu2"]                   # model C; BASE alone (smu2 = 0) is model B
X0 = {"c": 0.04, "rho": 0.9, "b1": -0.09, "b2": 0.0045, "log_tau2": 0.19, "log_sigma2": 9.92, "log_k": 7.4,
      "a0": -1.4, "a1": 0.16, "log_Pr": 1.34, "mv": 0.11, "log_Pv": 1.74, "u0": -1.4, "u1": 0.0,
      "log_Pu": 1.3, "log_smu2": 0.0}


def unpack(x, names):
    p = dict(zip(names, x))
    for n in list(p):
        if n.startswith("log_"):
            p[n[4:]] = np.exp(p[n])
    p.setdefault("smu2", 0.0)
    return p


def entry_prior(p, age):
    """Prior mean and variance of theta_0 - mu_i for every player (by group), at the given ages."""
    m, P = np.full(N, p["mv"]), np.full(N, p["Pv"])
    m[DR], P[DR] = p["a0"] + p["a1"] * (age[DR] - 22), p["Pr"]
    m[UD], P[UD] = p["u0"] + p["u1"] * (age[UD] - 22), p["Pu"]
    return m, P


def kalman(p, y=Y, grid=False):
    """Log-likelihood. grid=True also returns, for every season after entry (missed seasons included), the
    predicted and filtered means and covariances of (theta, mu)."""
    a, m_ = np.zeros(N), np.zeros(N)
    P11, P12, P22 = np.zeros(N), np.zeros(N), np.zeros(N)
    rho, smu2 = p["rho"], p["smu2"]
    keys = ["theta_pred", "P_pred", "theta_filt", "P_filt", "mu_filt", "Pmu_filt", "cov_filt"]
    G = {k: np.full((T, N), np.nan) for k in keys}
    ll = 0.0
    for t in range(T):
        age = AGE[t]
        old = FIRST_T < t
        a[old] = (p["c"] + p["b1"] * (age[old] - 27) + p["b2"] * (age[old] - 27) ** 2
                  + rho * a[old] + (1 - rho) * m_[old])
        p11, p12, p22 = P11[old], P12[old], P22[old]
        P11[old] = rho ** 2 * p11 + 2 * rho * (1 - rho) * p12 + (1 - rho) ** 2 * p22 + p["tau2"]
        P12[old] = rho * p12 + (1 - rho) * p22
        new = FIRST_T == t
        pm, pv = entry_prior(p, age)
        a[new], m_[new] = pm[new], 0.0
        P11[new], P12[new], P22[new] = pv[new] + smu2, smu2, smu2
        entered = FIRST_T <= t
        if grid:
            G["theta_pred"][t, entered], G["P_pred"][t, entered] = a[entered], P11[entered]
        obs = ~np.isnan(y[t])
        poss = POSS[t, obs]
        s = poss / (poss + p["k"])
        p11, p12, p22 = P11[obs], P12[obs], P22[obs]
        F = s ** 2 * p11 + p["sigma2"] * s ** 2 / poss
        v = y[t, obs] - s * a[obs]
        ll += -0.5 * np.sum(np.log(2 * np.pi * F) + v ** 2 / F)
        k1, k2 = p11 * s / F, p12 * s / F
        a[obs] += k1 * v
        m_[obs] += k2 * v
        P11[obs], P12[obs], P22[obs] = p11 - k1 * s * p11, p12 - k1 * s * p12, p22 - k2 * s * p12
        if grid:
            for k, v_ in zip(keys[2:], (a, P11, m_, P22, P12)):
                G[k][t, entered] = v_[entered]
    return (ll, G) if grid else ll


def fit(names, se=True, x0=None):
    def negll(x):
        v = -kalman(unpack(x, names))
        return v if np.isfinite(v) else 1e12
    x0 = {**X0, **(x0 or {})}
    r = minimize(negll, np.array([x0[n] for n in names]), method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 50000})
    r = minimize(negll, r.x, method="Nelder-Mead", options={"maxiter": 40000, "xatol": 1e-6, "fatol": 1e-6})
    out = {"est": pd.Series(r.x, names), "p": unpack(r.x, names), "loglik": -r.fun, "conv": r.success}
    if se:
        # pinv: log_Pu sits at its boundary (Pu -> 0), where the likelihood is flat and the Hessian singular;
        # its SE is meaningless, the others are unaffected.
        out["se"] = pd.Series(np.sqrt(np.abs(np.diag(np.linalg.pinv(approx_hess3(r.x, negll))))), names)
    return out


#%%
# ---------- FIT: model B (no random effect; the model exported since 2026-12-13) ----------
fB = fit(BASE)
P_ = fB["p"]                                  # unpack sets smu2 = 0
print(f"Model B (split priors, no mu_i): loglik {fB['loglik']:.2f}, converged {fB['conv']}  "
      f"(record section 15: -11131.4)")
assert abs(kalman({**P_, "smu2": 1e-12}) - fB["loglik"]) < 1e-6, "the (theta, mu) filter with smu2 -> 0 must be B"
tab = pd.DataFrame({"est": fB["est"], "se": fB["se"]})
tab["natural"] = [np.exp(e) if n.startswith("log_") else e for n, e in zip(tab.index, tab["est"])]
print(tab.round(4).to_string())

#%%
# ---------- EXPORTS ----------
# theta_filtered.csv: per player and season after entry (missed seasons included; filtered = predicted there).
# theta_pred = E[theta_t | RAPM up to t-1], theta_filt = E[theta_t | RAPM up to t]; mu_filt etc. = the filtered
# permanent level and the (theta, mu) covariance. Regression-calibration proxies for the contract and exit
# models (see state_space_rating.py section 2b). Parameters: the full-sample fit.
_, G = kalman(P_, grid=True)
t_idx, i_idx = np.nonzero(~np.isnan(G["theta_pred"]))
grid = pd.DataFrame({"player_id": players[i_idx], "season": np.array(SEASONS_EXT)[t_idx],
                     "age": AGE[t_idx, i_idx], "observed": ~np.isnan(Y[t_idx, i_idx]),
                     "group": np.select([DR[i_idx], UD[i_idx]], ["drafted", "undrafted"], "other"),
                     **{k: v[t_idx, i_idx] for k, v in G.items()}})
grid.to_csv(PROCESSED / "theta_filtered.csv", index=False)

# Warm-start belief for the simulation's initial veterans. HEURISTIC: the league starts as if it had watched each
# veteran for years. P0 = median filtered variance of theta in observed seasons from the 3rd after entry on. The
# simulation turns it into ONE pseudo-measurement of theta whose noise makes the posterior variance of theta equal
# P0 (useful_objects/talent_model.sample_vets); the belief about mu then follows from the filter. (Element-wise
# medians of the 2x2 filtered covariance are not a valid posterior of the veteran prior.)
years_in = grid.groupby("player_id").cumcount()
est = grid[grid["observed"] & (years_in >= 2)]
S0 = {"P0_vet_belief": float(est["P_filt"].median())}
print(f"P0 (median filtered var of theta, established veterans) = {S0['P0_vet_belief']:.3f}; "
      f"median filtered var of mu {est['Pmu_filt'].median():.3f}, cov {est['cov_filt'].median():.3f}")

params = {**{k: float(v) for k, v in P_.items()}, "d1": 0.0, "d2": 0.0, **S0}
with open(PROCESSED / "state_space_params.json", "w") as f:
    json.dump(params, f, indent=2)
shutil.copy(PROCESSED / "state_space_params.json", SAMPLERS / "talent_model" / "state_space_params.json")

# Entry ages of the two entrant groups, on the same players as their talent priors: drafted rookies (the simulation's
# draftees) and undrafted entrants (its replacement players). Same discretised lognormal as the veteran age sampler
# (fit_primitives.py). Since 2026-12-11 the drafted-rookie age sampler is fitted here, on drafted rookies only;
# fit_primitives.py fitted it on every first season (undrafted players and returnees included) and no longer
# writes it.
for name, grp, fname in [("Drafted rookie", DR, "rookie_age_distribution.json"),
                         ("Undrafted entrant", UD, "undrafted_age_distribution.json")]:
    ages_ = AGE[FIRST_T[grp], np.flatnonzero(grp)]
    dist_ = AgeDistribution.fit(np.round(ages_), min_age=19)
    dist_.save(f"{SAMPLERS}/primitives/{fname}")
    print(f"{name} entry ages: mean {ages_.mean():.2f} (n = {len(ages_)}); lognormal mu {dist_.mu:.3f}, "
          f"sigma {dist_.sigma:.3f}")
print(f"Saved theta_filtered.csv ({len(grid)} rows), state_space_params.json (also copied to the simulation's "
      f"samplers), rookie and undrafted age samplers")

# Check: grid filtered values on observed seasons follow the transition from the previous season
g = grid.sort_values(["player_id", "season"])
prev_t, prev_m = g.groupby("player_id")["theta_filt"].shift(), g.groupby("player_id")["mu_filt"].shift()
step = prev_t.notna()
expect = (P_["c"] + P_["rho"] * prev_t[step] + (1 - P_["rho"]) * prev_m[step]
          + P_["b1"] * (g.loc[step, "age"] - 27) + P_["b2"] * (g.loc[step, "age"] - 27) ** 2)
np.testing.assert_allclose(g.loc[step, "theta_pred"], expect)
print("theta grid checks passed")
