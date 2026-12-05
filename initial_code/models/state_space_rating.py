#%%
# State-space model of latent player talent, fitted by maximum likelihood with a Kalman filter.
# Reads own_rapm_entries.csv (built by processing/build_own_rapm.py: our own single-season RAPM,
# ridge with lambda = 2000, prior mean 0).
#
#   Transition:  theta_{t+1} = c + rho*theta_t + b1*(age-27) + b2*(age-27)^2 + w,   w ~ N(0, tau2)
#                (applied once per season, also through seasons a player misses)
#   Measurement: RAPM_t = s*theta_t + s*u,  s = poss/(poss+k),  u ~ N(0, sigma2/poss)
#                APPROXIMATION: this is ridge shrinkage for an orthogonal design (each player shrunk on his
#                own). Expected if it holds: k close to lambda = 2000, sigma2 close to the stint-level
#                residual variance (~8800).
#   First season: rookies   theta ~ N(a0 + a1*(age-22), Pr)       [age only: draft pick is an outcome in the sim]
#                 others    theta ~ N(mv, Pv)                     [already in the league when the data start]
#
# HEURISTIC (rookie flag): drafted players are rookies iff draft_year >= 2006 (they cannot have played
#   before the data start). Undrafted players are rookies iff first seen after 2006-07; this misclassifies
#   undrafted players returning from an absence. Drafted players with draft_year < 2006 who are first seen
#   after 2006-07 (returnees or late arrivals) are treated as "others".
#
# KNOWN LIMITATION (left for later): talent evolves independently of playing time.
#   Possessions only tell the model how noisy a season's RAPM is. They are NOT used as evidence of how
#   good a player is. But coaches give more minutes to players they think are better, so minutes do carry
#   that information. Symptom in the real data: heavy-minute players beat the model's forecast (+0.39 SD)
#   and light-minute players fall short of it (-0.37 SD).
#   Likely consequence (rough size from the check in section 5, which assumes a simple rule for how minutes
#   follow talent): the rookie talent mean is too optimistic by about 0.7 points and the yearly talent
#   shocks are about 20% too small. rho, the measurement parameters (k, sigma2) and roughly the age curve
#   are unaffected. Possible fixes: simulation-based bias correction, or using minutes as a second signal
#   of talent.
#   It also explains most of the "thin right tail": observed RAPM is right-skewed (skew 0.39) while the model's
#   simulated RAPM is symmetric. Simulating symmetric Gaussian talent but giving minutes to the better players
#   gives skew ~0.24 and fixes p05/p95 (the better players are shrunk less, the worse ones are pulled to 0).
#   A two-component mixture for entry talent was tried and rejected: +2.9 loglik for 6 extra parameters
#   (AIC worse), parameters not identified across starting values.
#   Minutes as a second LINEAR measurement of talent (log minutes per game = alpha + beta*theta + e) was also
#   tried and rejected: minutes vs talent is a hockey stick (flat ~15 MPG below average, rising and capping at
#   ~35 MPG above), so the linear fit redefined talent as playing time (rookie variance 3.8 -> 15.9). A
#   simulation-based bias correction is in section 8a instead.
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy import stats
from statsmodels.tools.numdiff import approx_hess3
import statsmodels.formula.api as smf

DATA = "../data/processed/own_rapm_entries.csv"
FIRST_YEAR = 2006
UNDRAFTED = 61


def load_panel(path=DATA):
    df = pd.read_csv(path)
    seasons = sorted(df["season"].unique())
    df["t"] = df["season"].map({s: i for i, s in enumerate(seasons)})
    df["draft_year"] = pd.to_numeric(df["draft_year"], errors="coerce")          # Undrafted -> NaN
    df["draft_position"] = pd.to_numeric(df["draft_position"], errors="coerce").fillna(UNDRAFTED)
    return df, seasons


def make_arrays(df, T):
    """Players x seasons arrays for the filter. Ages advance one year per season from the first season."""
    players = np.sort(df["player_id"].unique())
    idx = {p: i for i, p in enumerate(players)}
    N = len(players)
    y = np.full((T, N), np.nan)
    poss = np.full((T, N), np.nan)
    col = df["player_id"].map(idx).to_numpy()
    y[df["t"], col] = df["rapm"]
    poss[df["t"], col] = df["possessions"]

    first = df.sort_values("t").groupby("player_id").first().loc[players]
    first_t = first["t"].to_numpy()
    age = first["age"].to_numpy()[None, :] + (np.arange(T)[:, None] - first_t[None, :])
    drafted = first["draft_year"].notna().to_numpy()
    rookie = np.where(drafted, first["draft_year"].to_numpy() >= FIRST_YEAR, first_t > 0)
    return {"players": players, "N": N, "T": T, "y": y, "poss": poss, "age": age,
            "first_t": first_t, "rookie": rookie, "draft": first["draft_position"].to_numpy()}


# ---------------- AGE CURVE ----------------
# Quadratic b1*(age-27) + b2*(age-27)^2 by default. SPLINE VARIANT: natural cubic regression spline with 5 df,
# centred (so the intercept c stays identified), knots from the ages in the data. Ages are whole years, so the
# basis is precomputed on a grid. FLAGGED: outside the data's age range the curve is held flat (ages clipped).
from patsy import dmatrix, build_design_matrices

AGE_GRID = np.arange(15, 56)
N_AGE_DF = 5
SPLINE_NAMES = [f"g{j}" for j in range(1, N_AGE_DF + 1)]


def make_age_basis(ages):
    lo, hi = ages.min(), ages.max()
    dm = dmatrix(f"cr(age, df={N_AGE_DF}, constraints='center') - 1", {"age": ages})
    return np.asarray(build_design_matrices([dm.design_info], {"age": np.clip(AGE_GRID, lo, hi)})[0])


def age_drift(p, age):
    """Age effect in the transition for talent at the given (new-season) age."""
    if "g1" in p:
        idx = np.clip(np.round(age).astype(int) - AGE_GRID[0], 0, len(AGE_GRID) - 1)
        return AGE_BASIS[idx] @ np.array([p[g] for g in SPLINE_NAMES])
    return p["b1"] * (age - 27) + p["b2"] * (age - 27) ** 2


# ---------------- PARAMETERS ----------------
# Optimised on an unconstrained scale: variances and k on log scale.
NAMES = ["c", "rho", "b1", "b2", "log_tau2", "log_sigma2", "log_k", "a0", "a1", "log_Pr", "mv", "log_Pv"]
DRAFT_NAMES = ["d1", "d2"]          # only in the diagnostic fit: rookie mean + d1*(pick-30) + d2*(pick-30)^2
SPLINE_MODEL_NAMES = [n for n in NAMES if n not in ("b1", "b2")] + SPLINE_NAMES   # age-spline variant


def unpack(x, names):
    p = dict(zip(names, x))
    for name in list(p):
        if name.startswith("log_"):
            p[name[4:]] = np.exp(p[name])
    p.setdefault("d1", 0.0)
    p.setdefault("d2", 0.0)
    return p


def kalman(p, d, keep=False, grid=False):
    """Log-likelihood. With keep=True also returns per-observation one-step diagnostics. With grid=True also
    returns (T, N) arrays of predicted and filtered talent for every season after entry, including seasons a
    player missed (there filtered = predicted)."""
    N, T = d["N"], d["T"]
    a, P = np.zeros(N), np.zeros(N)
    ll, rows = 0.0, []
    G = {k: np.full((T, N), np.nan) for k in ("theta_pred", "P_pred", "theta_filt", "P_filt")}
    for t in range(T):
        age = d["age"][t]
        old = d["first_t"] < t
        a[old] = p["c"] + p["rho"] * a[old] + age_drift(p, age[old])
        P[old] = p["rho"] ** 2 * P[old] + p["tau2"]

        new = d["first_t"] == t
        rk, vt = new & d["rookie"], new & ~d["rookie"]
        pick = d["draft"][rk] - 30
        a[rk] = p["a0"] + p["a1"] * (age[rk] - 22) + p["d1"] * pick + p["d2"] * pick ** 2
        P[rk] = p["Pr"]
        a[vt], P[vt] = p["mv"], p["Pv"]
        entered = d["first_t"] <= t
        if grid:
            G["theta_pred"][t, entered], G["P_pred"][t, entered] = a[entered], P[entered]

        obs = ~np.isnan(d["y"][t])
        poss = d["poss"][t, obs]
        s = poss / (poss + p["k"])
        H = p["sigma2"] * s ** 2 / poss
        v = d["y"][t, obs] - s * a[obs]
        F = s ** 2 * P[obs] + H
        ll += -0.5 * np.sum(np.log(2 * np.pi * F) + v ** 2 / F)
        if keep:
            rows.append(pd.DataFrame({"t": t, "i": np.flatnonzero(obs), "pred_theta": a[obs], "pred_var": P[obs],
                                      "y": d["y"][t, obs], "pred_y": s * a[obs], "F": F, "poss": poss,
                                      "age": age[obs], "first_obs": new[obs], "rookie": d["rookie"][obs],
                                      "years_in": t - d["first_t"][obs]}))
        K = P[obs] * s / F
        a[obs] = a[obs] + K * v
        P[obs] = P[obs] - K * s * P[obs]
        if grid:
            G["theta_filt"][t, entered], G["P_filt"][t, entered] = a[entered], P[entered]

        if keep:
            rows[-1]["filt_theta"] = a[obs]
            rows[-1]["filt_var"] = P[obs]
    if grid:
        return ll, G
    if keep:
        out = pd.concat(rows, ignore_index=True)
        out["z"] = (out["y"] - out["pred_y"]) / np.sqrt(out["F"])
        return ll, out
    return ll


X0 = {"c": -0.2, "rho": 0.8, "b1": -0.05, "b2": -0.005, "log_tau2": np.log(1.0), "log_sigma2": np.log(8800),
      "log_k": np.log(2000), "a0": -1.5, "a1": -0.1, "log_Pr": np.log(2.0), "mv": 0.0, "log_Pv": np.log(4.0),
      "d1": 0.0, "d2": 0.0, **{g: 0.0 for g in SPLINE_NAMES}}


def fit(d, names=NAMES, fixed=None, se=True):
    """MLE. fixed: dict of parameters held at a value (e.g. {"rho": 1.0} for the random-walk test)."""
    fixed = fixed or {}
    free = [n for n in names if n not in fixed]

    def negll(x):
        val = -kalman(unpack(np.r_[x, list(fixed.values())], free + list(fixed)), d)
        return val if np.isfinite(val) else 1e12

    x0 = np.array([X0[n] for n in free])
    res = minimize(negll, x0, method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 50000})
    res = minimize(negll, res.x, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-6})
    est = pd.Series(res.x, index=free)
    out = {"est": est, "loglik": -res.fun, "p": unpack(np.r_[res.x, list(fixed.values())], free + list(fixed)),
           "converged": res.success}
    if se:
        H = approx_hess3(res.x, negll)
        out["se"] = pd.Series(np.sqrt(np.diag(np.linalg.inv(H))), index=free)
    return out


def simulate(p, d, rng):
    """Synthetic RAPM with the same structure (entry, gaps, ages, possessions) as the real panel."""
    N, T = d["N"], d["T"]
    theta = np.zeros(N)
    y = np.full((T, N), np.nan)
    for t in range(T):
        age = d["age"][t]
        old = d["first_t"] < t
        theta[old] = (p["c"] + p["rho"] * theta[old] + age_drift(p, age[old])
                      + rng.normal(0, np.sqrt(p["tau2"]), old.sum()))
        new = d["first_t"] == t
        rk, vt = new & d["rookie"], new & ~d["rookie"]
        theta[rk] = p["a0"] + p["a1"] * (age[rk] - 22) + rng.normal(0, np.sqrt(p["Pr"]), rk.sum())
        theta[vt] = p["mv"] + rng.normal(0, np.sqrt(p["Pv"]), vt.sum())
        obs = ~np.isnan(d["y"][t])
        poss = d["poss"][t, obs]
        s = poss / (poss + p["k"])
        y[t, obs] = s * theta[obs] + s * rng.normal(0, np.sqrt(p["sigma2"] / poss))
    return {**d, "y": y}


def report(f, title):
    print(f"\n=== {title} ===  loglik = {f['loglik']:.1f}  converged = {f['converged']}")
    tab = pd.DataFrame({"est": f["est"], "se": f.get("se")})
    for n in tab.index:
        if n.startswith("log_"):
            tab.loc[n, "natural"] = np.exp(tab.loc[n, "est"])
    print(tab.round(4).to_string())


df, SEASONS = load_panel()
D = make_arrays(df, len(SEASONS))
AGE_BASIS = make_age_basis(df["age"].to_numpy())
print(f"{D['N']} players, {len(df)} player-seasons, rookies: {D['rookie'].sum()}, "
      f"others: {(~D['rookie']).sum()} (of which first seen after 2006-07: {((~D['rookie']) & (D['first_t'] > 0)).sum()})")
first_age = D["age"][D["first_t"], np.arange(D["N"])]
print("Undrafted 'rookies' aged 27+ at entry (possible returnees):",
      int((D["rookie"] & (D["draft"] == UNDRAFTED) & (first_age >= 27)).sum()))


#%%
# ================= 1. PARAMETER RECOVERY ON SYNTHETIC DATA =================
TRUE = {"c": -0.3, "rho": 0.85, "b1": -0.08, "b2": -0.01, "log_tau2": np.log(0.8), "log_sigma2": np.log(8800),
        "log_k": np.log(2000), "a0": -1.8, "a1": -0.15, "log_Pr": np.log(2.5), "mv": 0.2, "log_Pv": np.log(5.0)}
rng = np.random.default_rng(1)
recovery = []
for rep in range(5):
    syn = simulate(unpack(np.array([TRUE[n] for n in NAMES]), NAMES), D, rng)
    f = fit(syn, se=(rep == 0))
    recovery.append(f["est"])
    if rep == 0:
        se0 = f["se"]
rec = pd.DataFrame(recovery)
print(pd.DataFrame({"true": pd.Series(TRUE), "mean_est": rec.mean(), "sd_est": rec.std(), "se_rep0": se0}).round(3))


#%%
# ================= 2. FIT ON REAL DATA =================
main = fit(D)
report(main, "Main model")
rw = fit(D, fixed={"rho": 1.0}, se=False)
lr = 2 * (main["loglik"] - rw["loglik"])
print(f"\nLR test rho = 1: stat = {lr:.2f}, p = {stats.chi2.sf(lr, 1):.4g}  (random-walk loglik {rw['loglik']:.1f})")
P_ = main["p"]
print(f"k = {P_['k']:.0f} (ridge lambda = 2000),  sigma2 = {P_['sigma2']:.0f} (stint residual var ~ 8800)")


#%%
# ================= 2b. EXPORT: filtered talent for the contract and exit models =================
# theta_pred = E[theta_t | RAPM up to t-1] (belief entering season t), theta_filt = E[theta_t | RAPM up to t].
# Used as REGRESSION CALIBRATION proxies for true talent (Carroll et al., Measurement Error in Nonlinear Models,
# ch. 4): the posterior mean has Berkson error, which does not attenuate a linear model (approximately so for
# logit / trees). FILTERED, never smoothed: whether later seasons exist depends on the exit / contract outcome,
# which would make the error differential. Parameters: naive main fit, estimated on the full sample.
# One extra season (no data) is appended so that contracts in 2018-19 get theta_pred from 2017-18.
import json

SEASONS_EXT = SEASONS + ["2018-19"]
D_ext = make_arrays(df, len(SEASONS_EXT))
_, G = kalman(P_, D_ext, grid=True)
t_idx, i_idx = np.nonzero(~np.isnan(G["theta_pred"]))
theta_grid = pd.DataFrame({"player_id": D_ext["players"][i_idx], "season": np.array(SEASONS_EXT)[t_idx],
                           "age": D_ext["age"][t_idx, i_idx], "observed": ~np.isnan(D_ext["y"][t_idx, i_idx]),
                           **{k: v[t_idx, i_idx] for k, v in G.items()}})
theta_grid.to_csv("../data/processed/theta_filtered.csv", index=False)
# P0: typical uncertainty about an established veteran = median filtered variance in observed seasons from the
# 3rd season after entry on. The simulation uses it to give its initial veterans a belief as if the league had
# watched them for years (HEURISTIC: avoids starting with no information about anyone).
years_in = theta_grid.groupby("player_id").cumcount()
P0 = float(theta_grid.loc[theta_grid["observed"] & (years_in >= 2), "P_filt"].median())
print(f"P0 (median filtered variance, observed seasons 3+ after entry) = {P0:.3f}")
with open("../data/processed/state_space_params.json", "w") as f:
    json.dump({**{k: float(v) for k, v in P_.items()}, "P0_vet_belief": P0}, f, indent=2)
print(f"Saved theta_filtered.csv ({len(theta_grid)} player-seasons) and state_space_params.json")

# Checks: the grid matches the one-step diagnostics on observed seasons; missed seasons follow the transition
_, inn_chk = kalman(P_, D, keep=True)
chk = theta_grid.merge(inn_chk.assign(player_id=D["players"][inn_chk["i"]],
                                      season=np.array(SEASONS)[inn_chk["t"]]), on=["player_id", "season"])
assert len(chk) == len(df)
np.testing.assert_allclose(chk["theta_pred"], chk["pred_theta"])
np.testing.assert_allclose(chk["theta_filt"], chk["filt_theta"])
g = theta_grid.sort_values(["player_id", "season"])
prev = g.groupby("player_id")["theta_filt"].shift()
step = prev.notna()
np.testing.assert_allclose(g.loc[step, "theta_pred"],
                           P_["c"] + P_["rho"] * prev[step] + age_drift(P_, g.loc[step, "age"].to_numpy()))
print("theta grid checks passed")


#%%
# ================= 3. TANKING-RELEVANT DIAGNOSTICS =================
_, inn = kalman(P_, D, keep=True)

# 3a. Tails: standardised one-step errors should be N(0,1). Right skew / excess kurtosis in the first
# observation of rookies = the rookie talent distribution has a longer right tail than the Gaussian prior.
def moments(z):
    return pd.Series({"n": len(z), "mean": z.mean(), "var": z.var(), "skew": stats.skew(z),
                      "ex_kurt": stats.kurtosis(z), "P(z>2)": (z > 2).mean(), "P(z<-2)": (z < -2).mean()})

print("\nStandardised one-step errors (N(0,1): P(z>2) = P(z<-2) = 0.023):")
groups = {"all": inn, "rookie first season": inn[inn.first_obs & inn.rookie],
          "rookie first season, poss > 1000": inn[inn.first_obs & inn.rookie & (inn.poss > 1000)],
          "later seasons": inn[~inn.first_obs], "later, poss > 2500": inn[~inn.first_obs & (inn.poss > 2500)]}
print(pd.DataFrame({k: moments(g["z"]) for k, g in groups.items()}).T.round(3))

# 3d. Systematic misfit: mean error by possessions, age, predicted talent, experience
for col, bins in [("poss", [0, 300, 1000, 2000, 3000, 4500, 8000]), ("age", [18, 21, 24, 27, 30, 33, 45]),
                  ("pred_theta", [-10, -3, -1.5, -0.5, 0.5, 1.5, 3, 10]), ("years_in", [-1, 0, 1, 2, 4, 12])]:
    g = inn.groupby(pd.cut(inn[col], bins), observed=True)["z"].agg(["mean", "var", "size"])
    print(f"\nStandardised error by {col}:")
    print(g.round(2).to_string())

#%%
# 3b. Draft-pick diagnostic: rookie mean with draft pick. Calibrates the scouting-signal noise in the sim.
# FLAGGED CALIBRATION: treats draft order as driven by one Gaussian signal theta + N(0, sigma_scout2).
dr = fit(D, names=NAMES + DRAFT_NAMES)
report(dr, "Rookie prior with draft pick (diagnostic)")
Pr, Pr_d = main["p"]["Pr"], dr["p"]["Pr"]
print(f"\nRookie talent variance: age only {Pr:.3f}, given pick {Pr_d:.3f} "
      f"-> share explained by the pick {1 - Pr_d / Pr:.2%}")
if Pr_d < Pr:
    print(f"Implied scouting noise: sigma_scout2 = {Pr * Pr_d / (Pr - Pr_d):.3f} "
          f"(sd {np.sqrt(Pr * Pr_d / (Pr - Pr_d)):.2f}) vs rookie talent sd {np.sqrt(Pr):.2f}")
q = dr["p"]
picks = np.array([1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 61])
print(pd.DataFrame({"pick": picks,
                    "E[theta | pick, age 20]": q["a0"] + q["a1"] * (20 - 22) + q["d1"] * (picks - 30) + q["d2"] * (picks - 30) ** 2,
                    "sd": np.sqrt(Pr_d)}).round(2).to_string(index=False))

#%%
# 3c. Development: expected talent path of a rookie by entry age (mean recursion of the transition)
paths = {}
for entry_age in (19, 20, 22):
    m = P_["a0"] + P_["a1"] * (entry_age - 22)
    path = [m]
    for age in range(entry_age + 1, 37):
        m = P_["c"] + P_["rho"] * m + P_["b1"] * (age - 27) + P_["b2"] * (age - 27) ** 2
        path.append(m)
    paths[f"entry age {entry_age}"] = pd.Series(path, index=range(entry_age, 37))
paths = pd.DataFrame(paths)
print("\nExpected talent by age (rookie entering at the given age):")
print(paths.round(2).to_string())
print("Peak age:", paths.idxmax().to_dict())
print(f"Talent sd one season later: {np.sqrt(P_['rho']**2 * P_['Pr'] + P_['tau2']):.2f}; "
      f"stationary sd: {np.sqrt(P_['tau2'] / (1 - P_['rho']**2)) if P_['rho'] < 1 else np.inf:.2f}")


#%%
# ================= 4. OUT-OF-SAMPLE COMPARISON (supporting) =================
# Expanding window: fit on seasons <= t, forecast RAPM in t+1 for players observed in both t and t+1.
# Both model families get poss_{t+1} (the state-space forecast needs it for the shrinkage factor s).
MIN_TRAIN = 3
pairs = df[["player_id", "t", "rapm", "possessions", "age", "draft_position"]].copy()
nxt = pairs.assign(t=pairs["t"] - 1).rename(columns={"rapm": "rapm_next", "possessions": "poss_next",
                                                     "age": "age_next"})[["player_id", "t", "rapm_next", "poss_next", "age_next"]]
lag2 = pairs.assign(t=pairs["t"] + 1)[["player_id", "t", "rapm"]].rename(columns={"rapm": "rapm_lag2"})
pairs = pairs.rename(columns={"rapm": "rapm_lag"}).merge(nxt, on=["player_id", "t"]).merge(lag2, on=["player_id", "t"], how="left")
pairs["missing_lag2"] = pairs["rapm_lag2"].isna().astype(int)
pairs["rapm_lag2"] = pairs["rapm_lag2"].fillna(0.0)
pairs["lp"] = np.log(pairs["poss_next"])

FORMULAS = {
    "OLS lag1+age": "rapm_next ~ rapm_lag + I(age_next-27) + I((age_next-27)**2)",
    "OLS lag1+lag2+age": "rapm_next ~ rapm_lag + rapm_lag2 + missing_lag2 + I(age_next-27) + I((age_next-27)**2)",
    "OLS lag1+age+draft": "rapm_next ~ rapm_lag + I(age_next-27) + I((age_next-27)**2)"
                          " + I(draft_position-30) + I((draft_position-30)**2)",
    "OLS lag1+lag2+age+poss": "rapm_next ~ (rapm_lag + rapm_lag2) * lp + missing_lag2 + I(age_next-27) + I((age_next-27)**2)",
    # Spline benchmarks (natural cubic regression splines, 5 df each): no linearity in last RAPM or age
    "OLS spline(lag)+spline(age)": "rapm_next ~ cr(rapm_lag, df=5) + cr(age_next, df=5)",
    "OLS spline(lag)+spline(age)+lag2+poss": "rapm_next ~ cr(rapm_lag, df=5) + cr(age_next, df=5) + rapm_lag2"
                                             " + missing_lag2 + lp + rapm_lag:lp",
}

rows = []
for t in range(MIN_TRAIN - 1, D["T"] - 1):
    test = pairs[pairs["t"] == t]
    train = pairs[pairs["t"] < t]                       # pairs whose next season is <= t
    preds = {"Persistence": (test["rapm_lag"].to_numpy(), np.full(len(test), np.nan))}
    for name, f_ in FORMULAS.items():
        m = smf.ols(f_, data=train).fit()
        preds[name] = (m.predict(test).to_numpy(), np.full(len(test), np.sqrt(m.scale)))

    # State-space: fit on seasons <= t, filter through t, one-step forecast for t+1
    Dt = {**D, "y": np.where(np.arange(D["T"])[:, None] <= t, D["y"], np.nan)}
    Dt1 = {**Dt, "y": np.where(np.arange(D["T"])[:, None] <= t + 1, D["y"], np.nan)}
    for ss_name, ss_names in [("State-space", NAMES), ("State-space, age spline", SPLINE_MODEL_NAMES)]:
        pt = fit(Dt, names=ss_names, se=False)["p"]
        _, inn_t = kalman(pt, Dt1, keep=True)          # one-step forecasts use info up to t only
        f1 = inn_t[inn_t["t"] == t + 1].assign(player_id=lambda x: D["players"][x["i"]])
        f1 = test[["player_id"]].merge(f1, on="player_id", how="left")
        preds[ss_name] = (f1["pred_y"].to_numpy(), np.sqrt(f1["F"].to_numpy()))

    for name, (mu, sd) in preds.items():
        rows.append(pd.DataFrame({"fold": SEASONS[t + 1], "model": name, "actual": test["rapm_next"].to_numpy(),
                                  "pred": mu, "sd": sd, "poss_next": test["poss_next"].to_numpy(),
                                  "train_mean": train["rapm_next"].mean()}))
    print("done fold", SEASONS[t + 1])

oof = pd.concat(rows, ignore_index=True)
oof["resid"] = oof["actual"] - oof["pred"]


def metrics(g):
    sse = (g["resid"] ** 2).sum()
    sst = ((g["actual"] - g["train_mean"]) ** 2).sum()
    out = {"n": len(g), "RMSE": np.sqrt(sse / len(g)), "bias": g["resid"].mean(), "R2_oos": 1 - sse / sst,
           "calib_slope": np.polyfit(g["pred"], g["actual"], 1)[0]}
    if g["sd"].notna().all():
        out["log_score"] = stats.norm.logpdf(g["actual"], g["pred"], g["sd"]).mean()
        out["cover90"] = (np.abs(g["resid"]) <= 1.645 * g["sd"]).mean()
    return pd.Series(out)


print("\nPooled out-of-sample (all test pairs):")
print(oof.groupby("model").apply(metrics).round(3).to_string())
print("\nPooled out-of-sample, poss_next > 2500:")
print(oof[oof["poss_next"] > 2500].groupby("model").apply(metrics).round(3).to_string())


#%%
# ================= 5. SELECTION CHECK: minutes depend on talent =================
# In the data, high-minute players beat the model's forecast and low-minute players fall short:
# coaches give minutes to players they think are good, and the model ignores that information.
# How much does ignoring it bias the parameters the simulation uses?
#
# Synthetic mechanism (mirrors the environment, which hands out fixed minute shares by rank within a team):
# simulate theta from the fitted model, then WITHIN each real team-season hand out that team's actual
# possession totals by rank of perceived talent theta + N(0, eta^2). This keeps the real distribution of
# playing time (injuries included) and only changes WHO gets it. eta = inf means no selection.
# SIMPLIFICATION: traded players belong to the team they played most minutes for.
# The rank rule is an assumption of this CHECK only (we never see true talent in real data, so the fake data
# need some rule for who gets the minutes). The model itself uses the actual possessions.
# Result (4 reps per eta, indicative): eta ~ 2 reproduces the real high-minutes pattern (+0.38 vs +0.39) but only
# half of the low-minutes one (-0.17 vs -0.37). At eta = 2: rookie mean a0 biased up ~0.7, tau2 down ~20%,
# rookie variance down ~10%. rho, k, sigma2 essentially unbiased. See KNOWN LIMITATION at the top of the file.
import glob

mins = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("../data/raw/season_minute_files/*.parquet"))])
team_of = (mins.groupby(["season", "player_id", "team"])["minutes"].sum().reset_index()
               .sort_values("minutes").groupby(["season", "player_id"]).tail(1))
cells = df.merge(team_of[["season", "player_id", "team"]], on=["season", "player_id"])
cells["i"] = cells["player_id"].map({p: i for i, p in enumerate(D["players"])})
groups = [(g["t"].to_numpy()[0], g["i"].to_numpy()) for _, g in cells.groupby(["t", "team"])]


def simulate_selected(p, d, eta, rng):
    """Like simulate(), but possessions are reassigned within team-season by rank of perceived talent."""
    N, T = d["N"], d["T"]
    theta_all = np.full((T, N), np.nan)
    theta = np.zeros(N)
    for t in range(T):
        age = d["age"][t]
        old = d["first_t"] < t
        theta[old] = (p["c"] + p["rho"] * theta[old] + age_drift(p, age[old])
                      + rng.normal(0, np.sqrt(p["tau2"]), old.sum()))
        new = d["first_t"] == t
        rk, vt = new & d["rookie"], new & ~d["rookie"]
        theta[rk] = p["a0"] + p["a1"] * (age[rk] - 22) + rng.normal(0, np.sqrt(p["Pr"]), rk.sum())
        theta[vt] = p["mv"] + rng.normal(0, np.sqrt(p["Pv"]), vt.sum())
        theta_all[t] = theta
    poss = d["poss"].copy()
    if np.isfinite(eta):
        for t, ids in groups:
            perceived = theta_all[t, ids] + rng.normal(0, eta, len(ids))
            poss[t, ids[np.argsort(-perceived)]] = np.sort(d["poss"][t, ids])[::-1]
    obs = ~np.isnan(d["y"])
    y = np.full((T, N), np.nan)
    s = poss[obs] / (poss[obs] + p["k"])
    y[obs] = s * theta_all[obs] + s * rng.normal(0, np.sqrt(p["sigma2"] / poss[obs]))
    return {**d, "y": y, "poss": poss}


def z_gradient(p, d):
    _, inn_ = kalman(p, d, keep=True)
    return inn_.groupby(pd.cut(inn_["poss"], [0, 300, 4500, 8000]), observed=True)["z"].mean().to_numpy()[[0, 2]]


real_grad = z_gradient(P_, D)
print(f"Real data: mean z at poss<300 = {real_grad[0]:.2f}, at poss>4500 = {real_grad[1]:.2f}")

KEY = ["c", "rho", "b1", "b2", "tau2", "sigma2", "k", "a0", "a1", "Pr", "mv", "Pv"]
rng = np.random.default_rng(7)
sel_rows = []
for eta in [np.inf, 3.0, 2.0, 1.0, 0.0]:
    for rep in range(4):
        syn = simulate_selected(P_, D, eta, rng)
        fs = fit(syn, se=False)
        grad = z_gradient(fs["p"], syn)
        sel_rows.append({"eta": eta, "rep": rep, "z_low": grad[0], "z_high": grad[1],
                         **{n: fs["p"][n] for n in KEY}})
    print("done eta", eta)
sel = pd.DataFrame(sel_rows)
summary = sel.groupby("eta")[["z_low", "z_high"] + KEY].mean()
truth = pd.Series({n: P_[n] for n in KEY}, name="truth")
print("\nMean estimates by perception noise eta (truth = fitted real-data values):")
print(pd.concat([summary.T, truth], axis=1).round(3).to_string())


#%%
# ================= 6. CALIBRATION: PREDICTIVE CHECKS, PIT, METRICS =================
# Two kinds of replicated data (y_rep), compared with the observed RAPM (y):
#  - ONE-STEP: y_rep ~ N(forecast, F), the model's forecast for each season using only EARLIER seasons
#    (parameters from the full-data fit). Stricter than Stan's usual check, which conditions on all data.
#  - GENERATIVE: whole careers simulated from the fitted model (same entry, gaps, ages and possessions).
#    Checks whether the model reproduces the marginal distribution. Caveat: in the simulation minutes do not
#    follow talent (see KNOWN LIMITATION), so mismatches by possessions are expected here.
# PIT = Phi((y - forecast) / sqrt(F)); calibrated forecasts give PIT ~ Uniform(0, 1).
from pathlib import Path
from plotnine import *

FIG_DIR = Path("../results/state_space_calibration")
FIG_DIR.mkdir(parents=True, exist_ok=True)
OBS, REP, OOS_COL = "#191919", "#257de0", "#f47230"          # observed, replicates, out-of-sample
N_REP = 100
rng = np.random.default_rng(11)

_, inn = kalman(P_, D, keep=True)
inn["sd"] = np.sqrt(inn["F"])
inn["pit"] = stats.norm.cdf(inn["z"])
inn["poss_bin"] = pd.cut(inn["poss"], [0, 500, 1500, 3000, 8000],
                         labels=["< 500 poss", "500-1500 poss", "1500-3000 poss", "> 3000 poss"])
inn["group"] = np.where(inn["first_obs"] & inn["rookie"], "rookie first season",
                        np.where(inn["first_obs"], "first season (veteran)", "later seasons"))

ss_oos = oof[oof["model"] == "State-space"].dropna(subset=["pred"]).copy()
ss_oos["z"] = ss_oos["resid"] / ss_oos["sd"]
ss_oos["pit"] = stats.norm.cdf(ss_oos["z"])

y_obs = inn["y"].to_numpy()
yrep_one = inn["pred_y"].to_numpy()[None, :] + inn["sd"].to_numpy()[None, :] * rng.standard_normal((N_REP, len(inn)))
obs_mask = ~np.isnan(D["y"])
order = np.argsort(np.ravel_multi_index((inn["t"], inn["i"]), D["y"].shape))     # inn rows -> D order
yrep_gen = np.stack([simulate(P_, D, rng)["y"][obs_mask] for _ in range(N_REP)])
y_obs_gen = D["y"][obs_mask]


def kde_lines(values, grid, label):
    return pd.DataFrame({"x": grid, "density": stats.gaussian_kde(values)(grid), "id": label})


def dens_overlay(y, yrep, title, n_lines=50):
    grid = np.linspace(np.quantile(y, 0.001) - 1, np.quantile(y, 0.999) + 1, 300)
    reps = pd.concat([kde_lines(yrep[r], grid, f"rep{r}") for r in range(n_lines)])
    return reps.assign(panel=title), kde_lines(y, grid, "y").assign(panel=title)


# ---- Plot 1: density overlay, both replicate types ----
r1, o1 = dens_overlay(y_obs, yrep_one, "One-step-ahead replicates")
r2, o2 = dens_overlay(y_obs_gen, yrep_gen, "Generative replicates (whole careers)")
for d_ in (r1, o1, r2, o2):
    d_["panel"] = pd.Categorical(d_["panel"], ["One-step-ahead replicates", "Generative replicates (whole careers)"])
p1 = (ggplot()
      + geom_line(pd.concat([r1, r2]), aes("x", "density", group="id"), color=REP, alpha=0.25, size=0.4)
      + geom_line(pd.concat([o1, o2]), aes("x", "density"), color=OBS, size=1)
      + facet_wrap("panel")
      + labs(x="Single-season RAPM", y="Density",
             title="Predictive check: observed RAPM (black) vs 50 model replicates (blue)")
      + theme_bw() + theme(figure_size=(11, 4.5)))
p1.save(FIG_DIR / "1_ppc_density_overlay.png", dpi=150, verbose=False)

# ---- Plot 2: density overlay by possessions (one-step and generative) ----
rows_r, rows_o = [], []
gen_bins = pd.cut(D["poss"][obs_mask], [0, 500, 1500, 3000, 8000], labels=inn["poss_bin"].cat.categories)
for kind, y_, yrep_, bins_ in [("One-step", y_obs, yrep_one, inn["poss_bin"].to_numpy()),
                               ("Generative", y_obs_gen, yrep_gen, np.asarray(gen_bins))]:
    for b in inn["poss_bin"].cat.categories:
        m = bins_ == b
        r, o = dens_overlay(y_[m], yrep_[:, m], b, n_lines=30)
        rows_r.append(r.assign(kind=kind))
        rows_o.append(o.assign(kind=kind))
rr, oo = pd.concat(rows_r), pd.concat(rows_o)
for d_ in (rr, oo):
    d_["panel"] = pd.Categorical(d_["panel"], inn["poss_bin"].cat.categories)
p2 = (ggplot()
      + geom_line(rr, aes("x", "density", group="id"), color=REP, alpha=0.25, size=0.4)
      + geom_line(oo, aes("x", "density"), color=OBS, size=1)
      + facet_grid("kind ~ panel", scales="free_y")
      + labs(x="Single-season RAPM", y="Density",
             title="Predictive check by possessions: observed (black) vs 30 replicates (blue)")
      + theme_bw() + theme(figure_size=(13, 6)))
p2.save(FIG_DIR / "2_ppc_density_by_possessions.png", dpi=150, verbose=False)

# ---- Plot 3: test statistics T(y_rep) vs T(y) ----
STATS = {"sd": np.std, "skewness": stats.skew, "p05": lambda x: np.quantile(x, 0.05),
         "p95": lambda x: np.quantile(x, 0.95), "p99": lambda x: np.quantile(x, 0.99), "max": np.max}
stat_rows, stat_obs, ppp = [], [], []
for kind, y_, yrep_ in [("One-step", y_obs, yrep_one), ("Generative", y_obs_gen, yrep_gen)]:
    for name, fn in STATS.items():
        t_rep = np.array([fn(r) for r in yrep_])
        t_obs = fn(y_)
        stat_rows.append(pd.DataFrame({"kind": kind, "stat": name, "value": t_rep}))
        stat_obs.append({"kind": kind, "stat": name, "value": t_obs})
        ppp.append({"kind": kind, "stat": name, "T(y)": t_obs, "mean T(y_rep)": t_rep.mean(),
                    "P(T(y_rep) >= T(y))": (t_rep >= t_obs).mean()})
sr, so = pd.concat(stat_rows), pd.DataFrame(stat_obs)
for d_ in (sr, so):
    d_["stat"] = pd.Categorical(d_["stat"], list(STATS))
p3 = (ggplot(sr, aes("value"))
      + geom_histogram(bins=25, fill=REP, alpha=0.7, color="white")
      + geom_vline(so, aes(xintercept="value"), color=OBS, size=1)
      + facet_grid("kind ~ stat", scales="free")
      + labs(x="Statistic value", y="Replicates",
             title="Test statistics: replicated (blue histogram) vs observed (black line)")
      + theme_bw() + theme(figure_size=(13, 5.5)))
p3.save(FIG_DIR / "3_ppc_test_statistics.png", dpi=150, verbose=False)

# ---- Plot 4: PIT histograms with 95% band for a uniform ----
N_BINS = 20
pit_df = pd.concat([pd.DataFrame({"pit": inn["pit"], "set": f"In-sample one-step (n={len(inn)})"}),
                    pd.DataFrame({"pit": ss_oos["pit"], "set": f"Out-of-sample, expanding window (n={len(ss_oos)})"})])
bands = []
for s_, g in pit_df.groupby("set"):
    n = len(g)
    lo, hi = stats.binom.ppf([0.025, 0.975], n, 1 / N_BINS) / (n / N_BINS)
    bands.append({"set": s_, "lo": lo, "hi": hi})
bands = pd.DataFrame(bands)
p4 = (ggplot(pit_df, aes("pit"))
      + geom_rect(bands, aes(xmin=0, xmax=1, ymin="lo", ymax="hi"), inherit_aes=False, fill="#d9d9d9", alpha=0.6)
      + geom_histogram(aes(y=after_stat("density")), binwidth=1 / N_BINS, boundary=0, fill=REP, color="white")
      + geom_hline(yintercept=1, linetype="dashed", color=OBS)
      + facet_wrap("set")
      + labs(x="PIT", y="Density", title="PIT histograms (grey band: 95% range per bin if calibrated)")
      + theme_bw() + theme(figure_size=(11, 4.5)))
p4.save(FIG_DIR / "4_pit_histograms.png", dpi=150, verbose=False)

# ---- Plot 5: PIT ECDF minus uniform, with 95% simultaneous (KS) band ----
ecdf_rows = []
for s_, g in pit_df.groupby("set"):
    u = np.sort(g["pit"].to_numpy())
    n = len(u)
    ecdf_rows.append(pd.DataFrame({"u": u, "diff": np.arange(1, n + 1) / n - u, "band": 1.358 / np.sqrt(n), "set": s_}))
ec = pd.concat(ecdf_rows)
p5 = (ggplot(ec, aes("u", "diff"))
      + geom_ribbon(aes(ymin="-band", ymax="band"), fill="#d9d9d9", alpha=0.6)
      + geom_hline(yintercept=0, color=OBS, linetype="dashed")
      + geom_line(color=REP, size=0.8)
      + facet_wrap("set")
      + labs(x="PIT", y="ECDF(PIT) - PIT",
             title="PIT ECDF difference (grey: 95% simultaneous band; outside = miscalibrated)")
      + theme_bw() + theme(figure_size=(11, 4.5)))
p5.save(FIG_DIR / "5_pit_ecdf_difference.png", dpi=150, verbose=False)

# ---- Plot 6: interval coverage, nominal vs empirical ----
levels = np.r_[0.1:1.0:0.05, 0.99]
cov_rows = []
for name, z_ in [("In-sample one-step", inn["z"]), ("Out-of-sample", ss_oos["z"])]:
    for lv in levels:
        cov_rows.append({"set": name, "nominal": lv, "empirical": (np.abs(z_) <= stats.norm.ppf(0.5 + lv / 2)).mean()})
cov = pd.DataFrame(cov_rows)
p6 = (ggplot(cov, aes("nominal", "empirical", color="set"))
      + geom_abline(slope=1, intercept=0, linetype="dashed", color="#999999")
      + geom_line(size=0.8) + geom_point(size=2)
      + scale_color_manual(values={"In-sample one-step": REP, "Out-of-sample": OOS_COL})
      + coord_equal()
      + labs(x="Nominal coverage of central interval", y="Empirical coverage", color="",
             title="Interval coverage (on the diagonal = calibrated)")
      + theme_bw() + theme(figure_size=(6.5, 6), legend_position="bottom"))
p6.save(FIG_DIR / "6_interval_coverage.png", dpi=150, verbose=False)

# ---- Plot 7: PIT by subgroup (in-sample one-step) ----
FACET_ORDER = list(inn["poss_bin"].cat.categories) + ["rookie first season", "first season (veteran)", "later seasons"]
sub = pd.concat([inn[["pit"]].assign(facet=inn["poss_bin"].astype(str)),
                 inn[["pit"]].assign(facet=inn["group"])])
sub["facet"] = pd.Categorical(sub["facet"], FACET_ORDER)      # row 1: by possessions, row 2: by career stage
p7 = (ggplot(sub, aes("pit"))
      + geom_histogram(aes(y=after_stat("density")), binwidth=0.1, boundary=0, fill=REP, color="white")
      + geom_hline(yintercept=1, linetype="dashed", color=OBS)
      + facet_wrap("facet", ncol=4)
      + labs(x="PIT", y="Density",
             title="PIT by subgroup (in-sample one-step). Rising = model too pessimistic, falling = too optimistic")
      + theme_bw() + theme(figure_size=(13, 6)))
p7.save(FIG_DIR / "7_pit_by_subgroup.png", dpi=150, verbose=False)


# ---- Metrics ----
def calib_metrics(y, mu, sd):
    z = (y - mu) / sd
    pit = stats.norm.cdf(z)
    crps = sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
    ks = stats.kstest(pit, "uniform")
    out = {"n": len(y), "mean z": z.mean(), "var z": z.var(), "mean PIT": pit.mean(), "var PIT (1/12=0.083)": pit.var(),
           "KS stat": ks.statistic, "KS p": ks.pvalue, "log score": stats.norm.logpdf(y, mu, sd).mean(),
           "CRPS": crps.mean(), "RMSE": np.sqrt(((y - mu) ** 2).mean())}
    for lv in (0.5, 0.8, 0.9, 0.95):
        out[f"cover{int(lv * 100)}"] = (np.abs(z) <= stats.norm.ppf(0.5 + lv / 2)).mean()
    return pd.Series(out)


met = {"In-sample one-step": calib_metrics(inn["y"], inn["pred_y"], inn["sd"]),
       "Out-of-sample": calib_metrics(ss_oos["actual"], ss_oos["pred"], ss_oos["sd"])}
for b, g in inn.groupby("poss_bin", observed=True):
    met[f"in-sample, {b}"] = calib_metrics(g["y"], g["pred_y"], g["sd"])
for b, g in inn.groupby("group"):
    met[f"in-sample, {b}"] = calib_metrics(g["y"], g["pred_y"], g["sd"])
met = pd.DataFrame(met).T
met.to_csv(FIG_DIR / "calibration_metrics.csv")
ppp = pd.DataFrame(ppp)
ppp.to_csv(FIG_DIR / "ppc_test_statistics.csv", index=False)
pd.set_option("display.width", 250)
print(met.round(3).to_string())
print("\nPosterior-predictive-style p-values (P(T(y_rep) >= T(y)); near 0 or 1 = misfit):")
print(ppp.round(3).to_string(index=False))
print("Figures in", FIG_DIR.resolve())


#%%
# ================= 8. ALTERNATIVES COMPARED: bias correction and spline benchmarks =================
# Needs sections 2 (P_), 4 (pairs, FORMULAS) and 5 (simulate_selected, groups) to have run.
#
# 8a. SIMULATION-BASED BIAS CORRECTION (minutes selection). Iterated: x_{j+1} = x_j - (mean naive fit on data
# simulated from x_j with selection - real-data estimate). Done on the optimisation scale (log variances).
# FLAGGED: depends on the assumed minutes rule (rank of talent + N(0, eta^2) within team). eta = 2 matched the
# high-minutes end of the real error pattern; eta = 1 and 3 are shown for sensitivity.
N_BC = 10


def naive_mean_fit(x, eta, rng, reps=N_BC):
    ests = [fit(simulate_selected(unpack(x, NAMES), D, eta, rng), se=False)["est"].to_numpy() for _ in range(reps)]
    return np.mean(ests, axis=0)


x_hat = main["est"].to_numpy() if "main" in globals() else fit(D, se=False)["est"].to_numpy()
rng = np.random.default_rng(21)
corrected = {}
for eta in [1.0, 2.0, 3.0]:
    x = x_hat.copy()
    for it in range(2):
        x = x - (naive_mean_fit(x, eta, rng) - x_hat)
    check = naive_mean_fit(x, eta, rng)               # should be close to x_hat if the correction worked
    corrected[eta] = x
    print(f"eta={eta}: max |naive fit of corrected - real estimate| = {np.abs(check - x_hat).max():.3f}")

KEYP = ["rho", "tau2", "a0", "a1", "Pr", "mv", "Pv", "c", "b1", "b2", "k", "sigma2"]
bc_tab = pd.DataFrame({"naive (real data)": {k: unpack(x_hat, NAMES)[k] for k in KEYP},
                       **{f"corrected, eta={e}": {k: unpack(x, NAMES)[k] for k in KEYP} for e, x in corrected.items()}})
print("\nParameters: naive vs bias-corrected")
print(bc_tab.round(3).to_string())
P_BC = unpack(corrected[2.0], NAMES)

# Age-spline variant of the state-space model (same model, flexible age curve)
spl = fit(D, names=SPLINE_MODEL_NAMES, se=False)
P_SPL = spl["p"]
aic = lambda f, k: 2 * k - 2 * f["loglik"]
print(f"\nAge spline: loglik {spl['loglik']:.1f} vs quadratic {main['loglik']:.1f}; "
      f"AIC {aic(spl, len(SPLINE_MODEL_NAMES)):.1f} vs {aic(main, len(NAMES)):.1f}")
ages_show = np.arange(20, 39, 2)
print(pd.DataFrame({"age": ages_show,
                    "quadratic drift": P_["c"] + age_drift(P_, ages_show),
                    "spline drift": P_SPL["c"] + age_drift(P_SPL, ages_show)}).round(2).to_string(index=False))
print(f"rho: quadratic {P_['rho']:.3f}, spline {P_SPL['rho']:.3f}; tau2: {P_['tau2']:.3f} vs {P_SPL['tau2']:.3f}")


#%%
# 8b. GENERATIVE CHECK: whole careers simulated, compared with the real RAPM distribution.
# The real data were produced WITH minutes selection, so the fair comparison simulates with selection too.
def gen_stats(p, eta, reps=20, seed=5):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        y_ = (simulate_selected(p, D, eta, r) if np.isfinite(eta) else simulate(p, D, r))["y"]
        v = y_[~np.isnan(y_)]
        out.append([v.std(), stats.skew(v), *np.quantile(v, [0.05, 0.95, 0.99])])
    return pd.Series(np.mean(out, axis=0), index=["sd", "skew", "p05", "p95", "p99"])


yv = D["y"][~np.isnan(D["y"])]
gen = pd.DataFrame({
    "observed": pd.Series([yv.std(), stats.skew(yv), *np.quantile(yv, [0.05, 0.95, 0.99])],
                          index=["sd", "skew", "p05", "p95", "p99"]),
    "naive params, no selection": gen_stats(P_, np.inf),
    "naive params, selection eta=2": gen_stats(P_, 2.0),
    "corrected params, selection eta=2": gen_stats(P_BC, 2.0),
    "age spline, no selection": gen_stats(P_SPL, np.inf),
    "age spline, selection eta=2": gen_stats(P_SPL, 2.0),
})
print("\nGenerative check (mean over 20 simulated leagues):")
print(gen.round(3).to_string())


#%%
# 8c. THREE-SEASONS-AHEAD CHECK (attenuation): from a player's RAPM in season t, simulate season t+3 the way the
# environment would (iterate the model with noise) and compare with the actual RAPM in t+3.
# In-sample parameters for every model (a diagnostic of compression, not a forecasting contest).
# OLS models are iterated on their own draws; the state-space model propagates the filtered talent from t.
K_AHEAD, R_DRAW = 3, 200
rng = np.random.default_rng(8)
base = df[["player_id", "t", "rapm", "age"]]
tgt = base.assign(t=base["t"] - K_AHEAD).rename(columns={"rapm": "actual"})[["player_id", "t", "actual"]]
poss_tgt = df[["player_id", "t", "possessions"]].assign(t=df["t"] - K_AHEAD).rename(columns={"possessions": "poss_tgt"})
kk = base.merge(tgt, on=["player_id", "t"]).merge(poss_tgt, on=["player_id", "t"])
print(f"\n{len(kk)} player-seasons with RAPM observed {K_AHEAD} seasons later")

draws = {}
for name in ["OLS lag1+age", "OLS spline(lag)+spline(age)"]:
    m = smf.ols(FORMULAS[name], data=pairs).fit()
    sd = np.sqrt(m.scale)
    cur = np.repeat(kk["rapm"].to_numpy()[None, :], R_DRAW, axis=0)
    for j in range(1, K_AHEAD + 1):
        X_ = pd.DataFrame({"rapm_lag": cur.ravel(), "age_next": np.tile(kk["age"].to_numpy() + j, R_DRAW)})
        cur = m.predict(X_).to_numpy().reshape(R_DRAW, -1) + rng.normal(0, sd, cur.shape)
    draws[name] = cur


def ss_ahead(p):
    _, inn_ = kalman(p, D, keep=True)
    st = inn_.assign(player_id=D["players"][inn_["i"]])[["player_id", "t", "filt_theta", "filt_var"]]
    z = kk.merge(st, on=["player_id", "t"], how="left")
    m_, v_ = z["filt_theta"].to_numpy(), z["filt_var"].to_numpy()
    for j in range(1, K_AHEAD + 1):
        age_ = z["age"].to_numpy() + j
        m_ = p["c"] + p["rho"] * m_ + age_drift(p, age_)
        v_ = p["rho"] ** 2 * v_ + p["tau2"]
    s = z["poss_tgt"].to_numpy() / (z["poss_tgt"].to_numpy() + p["k"])
    sd_ = np.sqrt(s ** 2 * v_ + p["sigma2"] * s ** 2 / z["poss_tgt"].to_numpy())
    return s * m_ + sd_ * rng.standard_normal((R_DRAW, len(z)))


draws["State-space"] = ss_ahead(P_)
draws["State-space, bias-corrected"] = ss_ahead(P_BC)
draws["State-space, age spline"] = ss_ahead(P_SPL)

act = kk["actual"].to_numpy()
top = kk["rapm"] >= kk["rapm"].quantile(0.9)
bot = kk["rapm"] <= kk["rapm"].quantile(0.1)
ahead = {}
for name, dr_ in draws.items():
    mu = dr_.mean(0)
    lo, hi = np.quantile(dr_, [0.05, 0.95], axis=0)
    ahead[name] = {"RMSE": np.sqrt(((act - mu) ** 2).mean()), "bias": (act - mu).mean(),
                   "cover90": ((act >= lo) & (act <= hi)).mean(),
                   "sd draws / sd actual": dr_.std() / act.std(),
                   "p95 draws": np.quantile(dr_, 0.95), "p99 draws": np.quantile(dr_, 0.99),
                   "bias, top decile at t": (act[top] - mu[top]).mean(),
                   "bias, bottom decile at t": (act[bot] - mu[bot]).mean()}
ahead = pd.DataFrame(ahead).T
print(f"\n{K_AHEAD}-seasons-ahead (actual: sd {act.std():.2f}, p95 {np.quantile(act, .95):.2f}, "
      f"p99 {np.quantile(act, .99):.2f}). Positive bias = model too pessimistic:")
print(ahead.round(3).to_string())


#%%
# ================= 9. VISUAL COMPARISON: BEST OLS vs STATE-SPACE =================
# Needs sections 2 (P_), 4 (oof, pairs, FORMULAS) and section 6's imports (plotnine, OBS/REP/OOS_COL colours).
# Best OLS = "OLS lag1+lag2+age+poss" (best OLS on out-of-sample RMSE and log score; its spline version is
# indistinguishable). Only these two models are plotted, to keep the figures readable.
#  - One-step: strict out-of-sample forecasts (expanding window), same test rows for both models.
#  - Generative ("career continuation"): both models start from each player's FIRST observed season (OLS cannot
#    generate a first season) and simulate the rest of his first unbroken run of seasons, using actual ages and
#    possessions. In-sample parameters for both.
#  - Attenuation: start at season t, simulate 3 seasons ahead (seasons t..t+3 all observed), compare by decile of RAPM at t.
from pathlib import Path
from plotnine import *

BEST_OLS = "OLS lag1+lag2+age+poss"
CMP_DIR = Path("../results/state_space_calibration/ols_vs_state_space")
CMP_DIR.mkdir(parents=True, exist_ok=True)
MODEL_COL = {"State-space": "#257de0", BEST_OLS: "#f47230"}
OBS_C = "#191919"
R_CMP = 100
rng = np.random.default_rng(31)
ols_all = smf.ols(FORMULAS[BEST_OLS], data=pairs).fit()
ols_sd = np.sqrt(ols_all.scale)

# ---------- one-step out-of-sample rows ----------
one = oof[oof["model"].isin(MODEL_COL)].copy()
one["pit"] = stats.norm.cdf(one["resid"] / one["sd"])
one["poss_bin"] = pd.cut(one["poss_next"], [0, 500, 1500, 3000, 8000],
                         labels=["< 500 poss", "500-1500 poss", "1500-3000 poss", "> 3000 poss"])
rep_one = {m: (g["pred"].to_numpy()[None, :] + g["sd"].to_numpy()[None, :] * rng.standard_normal((R_CMP, len(g))))
           for m, g in one.groupby("model")}
y_one = one[one["model"] == "State-space"]["actual"].to_numpy()
assert np.allclose(y_one, one[one["model"] == BEST_OLS]["actual"].to_numpy())


# ---------- segments: a start season plus k following observed seasons ----------
obs_key = {(p, t): (r, a, ps) for p, t, r, a, ps in df[["player_id", "t", "rapm", "age", "possessions"]].itertuples(index=False)}
_, inn_f = kalman(P_, D, keep=True)
filt = {(D["players"][i], t): (m, v) for t, i, m, v in inn_f[["t", "i", "filt_theta", "filt_var"]].itertuples(index=False)}


def make_segments(starts, k_steps):
    """starts: list of (player, t). k_steps: list of how many following seasons to simulate."""
    K = max(k_steps)
    n = len(starts)
    seg = {"start_rapm": np.empty(n), "lag2": np.zeros(n), "miss2": np.ones(n), "m0": np.empty(n), "v0": np.empty(n),
           "age": np.full((n, K), np.nan), "poss": np.full((n, K), np.nan), "actual": np.full((n, K), np.nan)}
    for j, ((p, t), k) in enumerate(zip(starts, k_steps)):
        seg["start_rapm"][j] = obs_key[(p, t)][0]
        if (p, t - 1) in obs_key:
            seg["lag2"][j], seg["miss2"][j] = obs_key[(p, t - 1)][0], 0
        seg["m0"][j], seg["v0"][j] = filt[(p, t)]
        for s in range(1, k + 1):
            r, a, ps = obs_key[(p, t + s)]
            seg["actual"][j, s - 1], seg["age"][j, s - 1], seg["poss"][j, s - 1] = r, a, ps
    return seg


def iterate_ols(seg, R):
    n, K = seg["age"].shape
    lag = np.repeat(seg["start_rapm"][None, :], R, 0)
    lag2 = np.repeat(seg["lag2"][None, :], R, 0)
    miss2 = np.repeat(seg["miss2"][None, :], R, 0)
    out = np.full((R, n, K), np.nan)
    for s in range(K):
        ok = ~np.isnan(seg["age"][:, s])
        X_ = pd.DataFrame({"rapm_lag": lag[:, ok].ravel(), "rapm_lag2": lag2[:, ok].ravel(),
                           "missing_lag2": miss2[:, ok].ravel(),
                           "age_next": np.tile(seg["age"][ok, s], R), "lp": np.tile(np.log(seg["poss"][ok, s]), R)})
        draw = ols_all.predict(X_).to_numpy().reshape(R, -1) + rng.normal(0, ols_sd, (R, ok.sum()))
        out[:, ok, s] = draw
        lag2[:, ok], miss2[:, ok], lag[:, ok] = lag[:, ok], 0, draw
    return out


def iterate_ss(seg, p, R):
    n, K = seg["age"].shape
    th = seg["m0"][None, :] + np.sqrt(seg["v0"])[None, :] * rng.standard_normal((R, n))
    out = np.full((R, n, K), np.nan)
    for s in range(K):
        ok = ~np.isnan(seg["age"][:, s])
        th[:, ok] = (p["c"] + p["rho"] * th[:, ok] + age_drift(p, seg["age"][ok, s])[None, :]
                     + rng.normal(0, np.sqrt(p["tau2"]), (R, ok.sum())))
        ps = seg["poss"][ok, s]
        sf = ps / (ps + p["k"])
        out[:, ok, s] = sf * th[:, ok] + sf * rng.normal(0, 1, (R, ok.sum())) * np.sqrt(p["sigma2"] / ps)
    return out


# career continuation: first unbroken run of each player
srt = df.sort_values(["player_id", "t"])
first_run = srt[srt.groupby("player_id")["t"].diff().fillna(1).ne(1).groupby(srt["player_id"]).cumsum() == 0]
runs = first_run.groupby("player_id")["t"].agg(["min", "size"])
runs = runs[runs["size"] > 1]
seg_c = make_segments(list(zip(runs.index, runs["min"])), list(runs["size"] - 1))
gen_c = {"State-space": iterate_ss(seg_c, P_, R_CMP), BEST_OLS: iterate_ols(seg_c, R_CMP)}
mask_c = ~np.isnan(seg_c["actual"])
y_gen = seg_c["actual"][mask_c]
rep_gen = {m: g[:, mask_c] for m, g in gen_c.items()}
poss_gen = seg_c["poss"][mask_c]
print(f"Career continuation: {len(runs)} players, {mask_c.sum()} simulated player-seasons")

# 3 seasons ahead
starts3 = [(p, t) for (p, t) in obs_key if all((p, t + s) in obs_key for s in (1, 2, 3))]
seg_3 = make_segments(starts3, [3] * len(starts3))
gen_3 = {"State-space": iterate_ss(seg_3, P_, R_CMP)[:, :, 2], BEST_OLS: iterate_ols(seg_3, R_CMP)[:, :, 2]}
y_3 = seg_3["actual"][:, 2]
print(f"3-seasons-ahead: {len(starts3)} starts")


# ---------- plots ----------
def dens(values, grid):
    return stats.gaussian_kde(values)(grid)


def overlay_density(y, reps, panel, n_lines=30):
    grid = np.linspace(np.quantile(y, 0.001) - 1, np.quantile(y, 0.999) + 1, 250)
    rows = [pd.DataFrame({"x": grid, "density": dens(r[i], grid), "id": f"{m}{i}", "model": m, "panel": panel})
            for m, r in reps.items() for i in range(n_lines)]
    return pd.concat(rows), pd.DataFrame({"x": grid, "density": dens(y, grid), "panel": panel})


PANELS = ["One-step (out-of-sample)", "Career continuation"]   # continuation = from first season
r1, o1 = overlay_density(y_one, rep_one, PANELS[0])
r2, o2 = overlay_density(y_gen, rep_gen, PANELS[1])
rr, oo = pd.concat([r1, r2]), pd.concat([o1, o2])
rr["panel"], oo["panel"] = pd.Categorical(rr["panel"], PANELS), pd.Categorical(oo["panel"], PANELS)
(ggplot()
 + geom_line(rr, aes("x", "density", group="id", color="model"), alpha=0.2, size=0.4)
 + geom_line(oo, aes("x", "density"), color=OBS_C, size=1)
 + scale_color_manual(values=MODEL_COL) + facet_wrap("panel")
 + labs(x="Single-season RAPM", y="Density", color="",
        title="Observed RAPM (black) vs 30 replicates per model")
 + guides(color=guide_legend(override_aes={"alpha": 1, "size": 1.5}))
 + theme_bw() + theme(figure_size=(11, 4.8), legend_position="bottom")
 ).save(CMP_DIR / "1_density_overlay.png", dpi=150, verbose=False)

# by possessions
BINS = [0, 500, 1500, 3000, 8000]
LAB = ["< 500 poss", "500-1500 poss", "1500-3000 poss", "> 3000 poss"]
rows_r, rows_o = [], []
for kind, y_, reps_, pv in [(PANELS[0], y_one, rep_one, one[one["model"] == "State-space"]["poss_next"].to_numpy()),
                            (PANELS[1], y_gen, rep_gen, poss_gen)]:
    b = pd.cut(pv, BINS, labels=LAB)
    for lab in LAB:
        m_ = np.asarray(b == lab)
        r_, o_ = overlay_density(y_[m_], {k: v[:, m_] for k, v in reps_.items()}, lab, n_lines=20)
        rows_r.append(r_.assign(kind=kind)); rows_o.append(o_.assign(kind=kind))
rr, oo = pd.concat(rows_r), pd.concat(rows_o)
for d_ in (rr, oo):
    d_["panel"] = pd.Categorical(d_["panel"], LAB); d_["kind"] = pd.Categorical(d_["kind"], PANELS)
(ggplot()
 + geom_line(rr, aes("x", "density", group="id", color="model"), alpha=0.2, size=0.4)
 + geom_line(oo, aes("x", "density"), color=OBS_C, size=1)
 + scale_color_manual(values=MODEL_COL) + facet_grid("kind ~ panel", scales="free_y")
 + labs(x="Single-season RAPM", y="Density", color="", title="By possessions: observed (black) vs 20 replicates per model")
 + guides(color=guide_legend(override_aes={"alpha": 1, "size": 1.5}))
 + theme_bw() + theme(figure_size=(13, 6.5), legend_position="bottom")
 ).save(CMP_DIR / "2_density_by_possessions.png", dpi=150, verbose=False)

# test statistics
STATS = {"sd": np.std, "skewness": stats.skew, "p05": lambda x: np.quantile(x, 0.05),
         "p95": lambda x: np.quantile(x, 0.95), "p99": lambda x: np.quantile(x, 0.99), "max": np.max}
srows, sobs, ptab = [], [], []
for kind, y_, reps_ in [(PANELS[0], y_one, rep_one), (PANELS[1], y_gen, rep_gen)]:
    for name, fn in STATS.items():
        t_obs = fn(y_)
        sobs.append({"kind": kind, "stat": name, "value": t_obs})
        for m, r_ in reps_.items():
            t_rep = np.array([fn(x) for x in r_])
            srows.append(pd.DataFrame({"kind": kind, "stat": name, "model": m, "value": t_rep}))
            ptab.append({"kind": kind, "stat": name, "model": m, "T(y)": t_obs, "mean T(y_rep)": t_rep.mean(),
                         "P(T(y_rep) >= T(y))": (t_rep >= t_obs).mean()})
sr, so = pd.concat(srows), pd.DataFrame(sobs)
for d_ in (sr, so):
    d_["stat"] = pd.Categorical(d_["stat"], list(STATS)); d_["kind"] = pd.Categorical(d_["kind"], PANELS)
(ggplot(sr, aes("value", fill="model"))
 + geom_histogram(bins=25, alpha=0.55, position="identity", color="white", size=0.2)
 + geom_vline(so, aes(xintercept="value"), color=OBS_C, size=1)
 + scale_fill_manual(values=MODEL_COL) + facet_grid("kind ~ stat", scales="free")
 + labs(x="Statistic value", y="Replicates", fill="", title="Test statistics: replicates per model vs observed (black line)")
 + theme_bw() + theme(figure_size=(14, 6), legend_position="bottom")
 ).save(CMP_DIR / "3_test_statistics.png", dpi=150, verbose=False)

# PIT histogram as outlines, PIT ECDF difference, coverage
pit_bins = np.linspace(0, 1, 21)
ph = []
for m, g in one.groupby("model"):
    h, _ = np.histogram(g["pit"], pit_bins, density=True)
    ph.append(pd.DataFrame({"x": np.r_[pit_bins[:-1], 1.0], "density": np.r_[h, h[-1]], "model": m}))
ph = pd.concat(ph)
n_one = len(y_one)
lo, hi = stats.binom.ppf([0.025, 0.975], n_one, 1 / 20) / (n_one / 20)
(ggplot(ph, aes("x", "density", color="model"))
 + annotate("rect", xmin=0, xmax=1, ymin=lo, ymax=hi, fill="#d9d9d9", alpha=0.6)
 + geom_step(size=1) + geom_hline(yintercept=1, linetype="dashed", color=OBS_C)
 + scale_color_manual(values=MODEL_COL)
 + labs(x="PIT", y="Density", color="", title=f"PIT histogram, out-of-sample (n={n_one}); grey: 95% range if calibrated")
 + theme_bw() + theme(figure_size=(8, 4.8), legend_position="bottom")
 ).save(CMP_DIR / "4_pit_histogram.png", dpi=150, verbose=False)

ec = []
for m, g in one.groupby("model"):
    u = np.sort(g["pit"].to_numpy())
    ec.append(pd.DataFrame({"u": u, "diff": np.arange(1, len(u) + 1) / len(u) - u, "model": m}))
ec = pd.concat(ec)
band = 1.358 / np.sqrt(n_one)
(ggplot(ec, aes("u", "diff", color="model"))
 + annotate("rect", xmin=0, xmax=1, ymin=-band, ymax=band, fill="#d9d9d9", alpha=0.6)
 + geom_hline(yintercept=0, linetype="dashed", color=OBS_C) + geom_line(size=0.8)
 + scale_color_manual(values=MODEL_COL)
 + labs(x="PIT", y="ECDF(PIT) - PIT", color="", title="PIT ECDF difference, out-of-sample (grey: 95% simultaneous band)")
 + theme_bw() + theme(figure_size=(8, 4.8), legend_position="bottom")
 ).save(CMP_DIR / "5_pit_ecdf_difference.png", dpi=150, verbose=False)

lv = np.r_[0.1:1.0:0.05, 0.99]
cov = pd.DataFrame([{"model": m, "nominal": l, "empirical": (np.abs(g["pit"] - 0.5) <= l / 2).mean()}
                    for m, g in one.groupby("model") for l in lv])
(ggplot(cov, aes("nominal", "empirical", color="model"))
 + geom_abline(slope=1, intercept=0, linetype="dashed", color="#999999")
 + geom_line(size=0.8) + geom_point(size=2) + scale_color_manual(values=MODEL_COL) + coord_equal()
 + labs(x="Nominal coverage of central interval", y="Empirical coverage", color="",
        title="Interval coverage, out-of-sample")
 + theme_bw() + theme(figure_size=(6.5, 6.5), legend_position="bottom")
 ).save(CMP_DIR / "6_interval_coverage.png", dpi=150, verbose=False)

# PIT by possessions (outlines)
pb = []
for (m, b), g in one.groupby(["model", "poss_bin"], observed=True):
    h, _ = np.histogram(g["pit"], np.linspace(0, 1, 11), density=True)
    pb.append(pd.DataFrame({"x": np.r_[np.linspace(0, 1, 11)[:-1], 1.0], "density": np.r_[h, h[-1]], "model": m, "bin": b}))
pb = pd.concat(pb)
pb["bin"] = pd.Categorical(pb["bin"], LAB)
(ggplot(pb, aes("x", "density", color="model"))
 + geom_step(size=0.9) + geom_hline(yintercept=1, linetype="dashed", color=OBS_C)
 + scale_color_manual(values=MODEL_COL) + facet_wrap("bin", ncol=4)
 + labs(x="PIT", y="Density", color="",
        title="PIT by possessions next season, out-of-sample. Rising = too pessimistic, falling = too optimistic")
 + theme_bw() + theme(figure_size=(13, 4.5), legend_position="bottom")
 ).save(CMP_DIR / "7_pit_by_possessions.png", dpi=150, verbose=False)

# attenuation: 3 seasons ahead by decile of RAPM at t
dec = pd.qcut(seg_3["start_rapm"], 10, labels=False)
att = [pd.DataFrame({"decile": np.arange(1, 11), "value": pd.Series(y_3).groupby(dec).mean().to_numpy(), "what": "Observed"})]
for m, g in gen_3.items():
    att.append(pd.DataFrame({"decile": np.arange(1, 11), "value": pd.Series(g.mean(0)).groupby(dec).mean().to_numpy(), "what": m}))
att = pd.concat(att)
(ggplot(att, aes("decile", "value", color="what"))
 + geom_line(size=1) + geom_point(size=2.5)
 + scale_color_manual(values={**MODEL_COL, "Observed": OBS_C})
 + scale_x_continuous(breaks=list(range(1, 11)))
 + labs(x="Decile of RAPM in season t (1 = worst, 10 = best)", y="Mean RAPM in season t+3", color="",
        title="Attenuation: three seasons ahead, simulated forward from season t")
 + theme_bw() + theme(figure_size=(9, 5.5), legend_position="bottom")
 ).save(CMP_DIR / "8_attenuation_3_ahead.png", dpi=150, verbose=False)


# ---------- metrics that differentiate the two ----------
def one_step_metrics(g):
    ks = stats.kstest(g["pit"], "uniform")
    hi_ = g["poss_next"] > 3000
    return pd.Series({"RMSE": np.sqrt((g["resid"] ** 2).mean()), "log score": stats.norm.logpdf(g["actual"], g["pred"], g["sd"]).mean(),
                      "cover90": (np.abs(g["pit"] - 0.5) <= 0.45).mean(), "KS p (PIT)": ks.pvalue,
                      "bias, poss>3000": g.loc[hi_, "resid"].mean(), "bias, poss<500": g.loc[g["poss_next"] < 500, "resid"].mean()})


def sim_metrics(y_, r_, start=None):
    mu = r_.mean(0)
    lo_, hi_ = np.quantile(r_, [0.05, 0.95], axis=0)
    out = {"RMSE": np.sqrt(((y_ - mu) ** 2).mean()), "cover90": ((y_ >= lo_) & (y_ <= hi_)).mean(),
           "sd ratio": r_.std() / y_.std(), "skew (obs %.2f)" % stats.skew(y_): np.mean([stats.skew(x) for x in r_]),
           "p99 (obs %.2f)" % np.quantile(y_, .99): np.mean([np.quantile(x, .99) for x in r_])}
    if start is not None:
        top, bot = start >= np.quantile(start, .9), start <= np.quantile(start, .1)
        out["bias top 10%"] = (y_[top] - mu[top]).mean()
        out["bias bottom 10%"] = (y_[bot] - mu[bot]).mean()
    return pd.Series(out)


pd.set_option("display.width", 250)
print("\nOne-step, out-of-sample (positive bias = model too pessimistic):")
print(one.groupby("model").apply(one_step_metrics).round(3).to_string())
print("\nCareer continuation from first season:")
print(pd.DataFrame({m: sim_metrics(y_gen, r_) for m, r_ in rep_gen.items()}).T.round(3).to_string())
print("\nThree seasons ahead:")
print(pd.DataFrame({m: sim_metrics(y_3, r_, seg_3["start_rapm"]) for m, r_ in gen_3.items()}).T.round(3).to_string())
pt = pd.DataFrame(ptab)
print("\nP(T(y_rep) >= T(y)) by model (near 0 or 1 = misfit):")
print(pt.pivot_table(index=["kind", "stat"], columns="model", values="P(T(y_rep) >= T(y))", observed=True).round(2).to_string())
print("Figures in", CMP_DIR.resolve())
