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

DATA = "../data/processed/own_rapm_box_entries.csv"     # own_rapm_entries.csv + BBRef WS/48, BPM (build_box_table.py)
FIRST_YEAR = 2006
UNDRAFTED = 61
# HEURISTIC (user-approved): box-score ratings are treated as missing below 50 possessions. There they are not
# Gaussian (WS/48 x 100 from -126 to +271, kurtosis 18.7 vs < 0.7 above 50 poss; BPM similar) and would drive the
# noise parameters. About 190 of 5,666 seasons. RAPM for those seasons is kept. Sensitivity: section 10.
BOX_MIN_POSS = 50


def load_panel(path=DATA):
    df = pd.read_csv(path)
    seasons = sorted(df["season"].unique())
    df["t"] = df["season"].map({s: i for i, s in enumerate(seasons)})
    df["draft_year"] = pd.to_numeric(df["draft_year"], errors="coerce")          # Undrafted -> NaN
    df["draft_position"] = pd.to_numeric(df["draft_position"], errors="coerce").fillna(UNDRAFTED)
    return df, seasons


def make_arrays(df, T, box_min_poss=BOX_MIN_POSS):
    """Players x seasons arrays for the filter. Ages advance one year per season from the first season.
    ws (WS/48 x 100) is NaN where unmatched or possessions < box_min_poss; it is used only by the WS model."""
    players = np.sort(df["player_id"].unique())
    idx = {p: i for i, p in enumerate(players)}
    N = len(players)
    y = np.full((T, N), np.nan)
    poss = np.full((T, N), np.nan)
    ws = np.full((T, N), np.nan)
    bpm = np.full((T, N), np.nan)
    col = df["player_id"].map(idx).to_numpy()
    y[df["t"], col] = df["rapm"]
    poss[df["t"], col] = df["possessions"]
    ws[df["t"], col] = np.where(df["possessions"] >= box_min_poss, df["ws48"], np.nan)
    bpm[df["t"], col] = np.where(df["possessions"] >= box_min_poss, df["bpm"], np.nan)

    first = df.sort_values("t").groupby("player_id").first().loc[players]
    first_t = first["t"].to_numpy()
    age = first["age"].to_numpy()[None, :] + (np.arange(T)[:, None] - first_t[None, :])
    drafted = first["draft_year"].notna().to_numpy()
    rookie = np.where(drafted, first["draft_year"].to_numpy() >= FIRST_YEAR, first_t > 0)
    return {"players": players, "N": N, "T": T, "y": y, "poss": poss, "ws": ws, "bpm": bpm, "age": age,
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
# WS VARIANT (section 10): Basketball-Reference WS/48 (x 100, wins per 4,800 minutes) as a second measurement of
# talent. RAPM stays the ANCHOR of theta's scale, so theta is in RAPM points in every model and can be compared.
#     RAPM_t = s*theta_t + s*u_t,                     u_t ~ N(0, sigma2/poss)          (unchanged)
#     WS_t   = m + g*theta_t + b_i + e_t,             e_t ~ N(0, om/poss),  corr(u_t, e_t) = r
#     b_i ~ N(0, phi2): a player's PERSISTENT box-score gap (WS/48 over- or under-rates some kinds of player),
#     constant over a career, independent of theta at entry (ASSUMPTION).
# Why b_i: in the earlier RAPM+BPM model (STATE_SPACE_RECORD), a box-score measurement without it made the
# one-step RAPM errors autocorrelated within player (0.087): theta absorbed the box score's bias.
# r (via r_z, r = tanh(r_z)) is identified only through the dynamics, so it is 0 unless r_z is passed.
# State (theta, b). Each measurement is a row: loading on theta, loading on b, offset, noise variance.
# The RAPM-only model is the special case with no WS row (b stays 0).
WS_NAMES = ["m", "g", "log_om", "log_phi2"]
WS_MODEL_NAMES = NAMES + WS_NAMES
WS_R_NAMES = WS_MODEL_NAMES + ["r_z"]


def unpack(x, names):
    p = dict(zip(names, x))
    for name in list(p):
        if name.startswith("log_"):
            p[name[4:]] = np.exp(p[name])
    p.setdefault("d1", 0.0)
    p.setdefault("d2", 0.0)
    p.setdefault("phi2", 0.0)
    p["r"] = np.tanh(p["r_z"]) if "r_z" in p else 0.0
    return p


def rapm_row(p, poss):
    """RAPM measurement: loading on theta, loading on b, offset, noise variance (ridge shrinkage s)."""
    s = poss / (poss + p["k"])
    return s, np.zeros_like(s), np.zeros_like(s), p["sigma2"] * s ** 2 / poss


def ws_row(p, poss):
    """WS/48 measurement: loading on theta, loading on b, offset, noise variance."""
    one_ = np.ones_like(poss)
    return p["g"] * one_, one_, p["m"] * one_, p["om"] / poss


def kalman(p, d, keep=False, grid=False):
    """Log-likelihood. With keep=True also returns per-observation one-step diagnostics. With grid=True also
    returns (T, N) arrays of predicted and filtered talent for every season after entry, including seasons a
    player missed (there filtered = predicted).
    State (theta, b): a, ab = means; P, Pb, Pc = var theta, var b, cov(theta, b)."""
    N, T = d["N"], d["T"]
    a, P = np.zeros(N), np.zeros(N)
    ab, Pb, Pc = np.zeros(N), np.zeros(N), np.zeros(N)
    use_ws = "g" in p
    ll, rows = 0.0, []
    G = {k: np.full((T, N), np.nan) for k in ("theta_pred", "P_pred", "theta_filt", "P_filt")}
    for t in range(T):
        age = d["age"][t]
        old = d["first_t"] < t
        a[old] = p["c"] + p["rho"] * a[old] + age_drift(p, age[old])
        P[old] = p["rho"] ** 2 * P[old] + p["tau2"]
        Pc[old] = p["rho"] * Pc[old]                    # b is constant: ab, Pb unchanged

        new = d["first_t"] == t
        rk, vt = new & d["rookie"], new & ~d["rookie"]
        pick = d["draft"][rk] - 30
        a[rk] = p["a0"] + p["a1"] * (age[rk] - 22) + p["d1"] * pick + p["d2"] * pick ** 2
        P[rk] = p["Pr"]
        a[vt], P[vt] = p["mv"], p["Pv"]
        ab[new], Pb[new], Pc[new] = 0.0, p["phi2"], 0.0
        entered = d["first_t"] <= t
        if grid:
            G["theta_pred"][t, entered], G["P_pred"][t, entered] = a[entered], P[entered]

        obs = ~np.isnan(d["y"][t])
        poss = d["poss"][t, obs]
        a_o, P_o, ab_o, Pb_o, Pc_o = a[obs], P[obs], ab[obs], Pb[obs], Pc[obs]
        zt, zb, off, H = rapm_row(p, poss)
        R1 = (zt * P_o + zb * Pc_o, zt * Pc_o + zb * Pb_o)          # RAPM row of Z P
        pred = zt * a_o + zb * ab_o + off
        F = R1[0] * zt + R1[1] * zb + H                            # marginal one-step variance of RAPM
        v = d["y"][t, obs] - pred
        two = ~np.isnan(d["ws"][t, obs]) if use_ws else np.zeros(obs.sum(), bool)
        one = ~two
        if keep:
            rows.append(pd.DataFrame({"t": t, "i": np.flatnonzero(obs), "pred_theta": a_o, "pred_var": P_o,
                                      "y": d["y"][t, obs], "pred_y": pred, "F": F, "poss": poss,
                                      "age": age[obs], "first_obs": new[obs], "rookie": d["rookie"][obs],
                                      "years_in": t - d["first_t"][obs]}))

        # RAPM only: one row
        ll += -0.5 * np.sum(np.log(2 * np.pi * F[one]) + v[one] ** 2 / F[one])
        K0, K1 = R1[0][one] / F[one], R1[1][one] / F[one]
        a_o[one] += K0 * v[one]
        ab_o[one] += K1 * v[one]
        P_o[one], Pc_o[one], Pb_o[one] = (P_o[one] - K0 * R1[0][one], Pc_o[one] - K0 * R1[1][one],
                                          Pb_o[one] - K1 * R1[1][one])

        # RAPM and WS: two rows, errors correlated r
        if two.any():
            A1 = (R1[0][two], R1[1][two])
            wt, wb, wo, H2 = ws_row(p, poss[two])
            A2 = (wt * P_o[two] + wb * Pc_o[two], wt * Pc_o[two] + wb * Pb_o[two])   # WS row of Z P
            H1 = H[two]
            v1 = v[two]
            v2 = d["ws"][t, obs][two] - (wt * a_o[two] + wb * ab_o[two] + wo)
            F11 = F[two]
            F12 = A1[0] * wt + A1[1] * wb + p["r"] * np.sqrt(H1 * H2)
            F22 = A2[0] * wt + A2[1] * wb + H2
            det = F11 * F22 - F12 ** 2
            ll += -0.5 * np.sum(np.log((2 * np.pi) ** 2 * det)
                                + (F22 * v1 ** 2 - 2 * F12 * v1 * v2 + F11 * v2 ** 2) / det)
            # gain K = P Z' F^{-1}; row j of P Z' = (A1[j], A2[j]), j = theta, b
            Kt = ((A1[0] * F22 - A2[0] * F12) / det, (A2[0] * F11 - A1[0] * F12) / det)
            Kb = ((A1[1] * F22 - A2[1] * F12) / det, (A2[1] * F11 - A1[1] * F12) / det)
            a_o[two] += Kt[0] * v1 + Kt[1] * v2
            ab_o[two] += Kb[0] * v1 + Kb[1] * v2
            P_o[two], Pc_o[two], Pb_o[two] = (P_o[two] - Kt[0] * A1[0] - Kt[1] * A2[0],
                                              Pc_o[two] - Kt[0] * A1[1] - Kt[1] * A2[1],
                                              Pb_o[two] - Kb[0] * A1[1] - Kb[1] * A2[1])
            if keep:                                    # marginal one-step WS forecast (diagnostics)
                rows[-1].loc[two, "ws"] = d["ws"][t, obs][two]
                rows[-1].loc[two, "pred_ws"] = d["ws"][t, obs][two] - v2
                rows[-1].loc[two, "F_ws"] = F22
                rows[-1].loc[two, "ws_z"] = v2 / np.sqrt(F22)
        a[obs], P[obs], ab[obs], Pb[obs], Pc[obs] = a_o, P_o, ab_o, Pb_o, Pc_o
        if grid:
            G["theta_filt"][t, entered], G["P_filt"][t, entered] = a[entered], P[entered]

        if keep:
            rows[-1]["filt_theta"] = a[obs]
            rows[-1]["filt_var"] = P[obs]
            rows[-1]["filt_b"], rows[-1]["filt_Pb"], rows[-1]["filt_Pc"] = ab[obs], Pb[obs], Pc[obs]
    if grid:
        return ll, G
    if keep:
        out = pd.concat(rows, ignore_index=True)
        out["z"] = (out["y"] - out["pred_y"]) / np.sqrt(out["F"])
        return ll, out
    return ll


X0 = {"c": -0.2, "rho": 0.8, "b1": -0.05, "b2": -0.005, "log_tau2": np.log(1.0), "log_sigma2": np.log(8800),
      "log_k": np.log(2000), "a0": -1.5, "a1": -0.1, "log_Pr": np.log(2.0), "mv": 0.0, "log_Pv": np.log(4.0),
      "d1": 0.0, "d2": 0.0, **{g: 0.0 for g in SPLINE_NAMES},
      "r_z": 0.0}
# Starting values for the WS measurement (WS/48 x 100: mean about 8, sd about 5; talent sd about 2 RAPM points)
X0_WS = {**X0, "m": 8.0, "g": 2.0, "log_om": np.log(15000), "log_phi2": np.log(4.0)}


def fit(d, names=NAMES, fixed=None, se=True, x0=None):
    """MLE. fixed: dict of parameters held at a value (e.g. {"rho": 1.0} for the random-walk test).
    x0: starting values (default X0; X0_WS for the WS model)."""
    fixed = fixed or {}
    free = [n for n in names if n not in fixed]

    def negll(x):
        val = -kalman(unpack(np.r_[x, list(fixed.values())], free + list(fixed)), d)
        return val if np.isfinite(val) else 1e12

    x0 = np.array([(x0 or X0)[n] for n in free])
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
    """Synthetic RAPM (and WS for the WS model) with the same structure (entry, gaps, ages, possessions) as the
    real panel."""
    N, T = d["N"], d["T"]
    theta = np.zeros(N)
    y = np.full((T, N), np.nan)
    ws = d["ws"].copy()
    bias = np.sqrt(p["phi2"]) * rng.normal(0, 1, N) if "g" in p else np.zeros(N)   # persistent b_i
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
        u = rng.normal(0, 1, obs.sum())
        y[t, obs] = s * theta[obs] + s * np.sqrt(p["sigma2"] / poss) * u
        if "g" in p:                                    # WS where the real panel has it, error corr r with RAPM
            e = np.sqrt(p["om"] / poss) * (p["r"] * u + np.sqrt(1 - p["r"] ** 2) * rng.normal(0, 1, obs.sum()))
            ws[t, obs] = np.where(np.isnan(d["ws"][t, obs]), np.nan, p["m"] + p["g"] * theta[obs] + bias[obs] + e)
    return {**d, "y": y, "ws": ws}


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
    u = rng.normal(0, 1, obs.sum())
    y[obs] = s * theta_all[obs] + s * np.sqrt(p["sigma2"] / poss[obs]) * u
    if "g" not in p:
        return {**d, "y": y, "poss": poss}
    # WS variant (section 10): WS for every observed season with (reassigned) possessions >= BOX_MIN_POSS
    bias = np.broadcast_to(np.sqrt(p["phi2"]) * rng.normal(0, 1, N), (T, N))       # persistent b_i
    e = np.sqrt(p["om"] / poss[obs]) * (p["r"] * u + np.sqrt(1 - p["r"] ** 2) * rng.normal(0, 1, obs.sum()))
    ws = np.full((T, N), np.nan)
    ws[obs] = np.where(poss[obs] >= BOX_MIN_POSS, p["m"] + p["g"] * theta_all[obs] + bias[obs] + e, np.nan)
    return {**d, "y": y, "poss": poss, "ws": ws}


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
    """RAPM draws iterated forward from the filtered theta at the start. With a player random effect (section 12),
    seg also holds the filtered permanent level (mu0, vmu, cmu = cov(theta, mu)): drawn jointly with theta, and
    theta reverts toward it."""
    n, K = seg["age"].shape
    z1 = rng.standard_normal((R, n))
    th = seg["m0"][None, :] + np.sqrt(seg["v0"])[None, :] * z1
    mu = 0.0
    if "mu0" in seg:
        l21 = seg["cmu"] / np.sqrt(seg["v0"])
        mu = seg["mu0"][None, :] + l21[None, :] * z1 + np.sqrt(np.maximum(seg["vmu"] - l21 ** 2, 0))[None, :] * rng.standard_normal((R, n))
    out = np.full((R, n, K), np.nan)
    for s in range(K):
        ok = ~np.isnan(seg["age"][:, s])
        mu_ok = mu[:, ok] if "mu0" in seg else 0.0
        th[:, ok] = (p["c"] + p["rho"] * th[:, ok] + (1 - p["rho"]) * mu_ok + age_drift(p, seg["age"][ok, s])[None, :]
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


#%%
# ================= 10. WS/48 AS A SECOND MEASUREMENT (model in WS VARIANT, top of file) =================
# Needs sections 2 (main, P_), 5 (simulate_selected, groups), 6 (FIG_DIR), 8a (P_BC) and 9 (seg_3, gen_3,
# iterate_ols, obs_key, starts3, MODEL_COL, OBS_C, R_CMP, BEST_OLS).
# The joint log-likelihood includes WS, so it cannot be compared with the RAPM-only one. Models are compared on
# predicting RAPM (the only thing both forecast), each filtering on its own information.
# RAPM is the anchor in both models, so theta (and the rookie prior) is in RAPM points in both.
# The exports (2b) still come from the RAPM-only model: switching them is a separate decision.
WS_DIR = FIG_DIR / "ws48"
WS_DIR.mkdir(parents=True, exist_ok=True)


# 10a. Check the (theta, b) update against a dense matrix Kalman filter on a few players, with r and phi2 > 0
def dense_loglik(p, d, cols):
    ll_ = 0.0
    for i in cols:
        x, Pm = None, None
        for t in range(d["first_t"][i], d["T"]):
            age_ = d["age"][t, i]
            if x is None:
                m0 = p["a0"] + p["a1"] * (age_ - 22) if d["rookie"][i] else p["mv"]
                x, Pm = np.array([m0, 0.0]), np.diag([p["Pr"] if d["rookie"][i] else p["Pv"], p["phi2"]])
            else:
                Tm = np.diag([p["rho"], 1.0])
                x = np.array([p["c"] + p["rho"] * x[0] + age_drift(p, np.array([age_]))[0], x[1]])
                Pm = Tm @ Pm @ Tm.T + np.diag([p["tau2"], 0.0])
            if np.isnan(d["y"][t, i]):
                continue
            n_ = d["poss"][t, i]
            s_ = n_ / (n_ + p["k"])
            H1, H2 = p["sigma2"] * s_ ** 2 / n_, p["om"] / n_
            Z1, o1 = np.array([s_, 0.0]), 0.0
            if np.isnan(d["ws"][t, i]):
                Z, R, yv, off_ = Z1[None, :], np.array([[H1]]), np.array([d["y"][t, i]]), np.array([o1])
            else:
                Z = np.vstack([Z1, [p["g"], 1.0]])
                c_ = p["r"] * np.sqrt(H1 * H2)
                R, yv, off_ = np.array([[H1, c_], [c_, H2]]), np.array([d["y"][t, i], d["ws"][t, i]]), np.array([o1, p["m"]])
            Fm = Z @ Pm @ Z.T + R
            mu0 = Z @ x + off_
            ll_ += stats.multivariate_normal.logpdf(yv, mu0, Fm)
            Kg = Pm @ Z.T @ np.linalg.inv(Fm)
            x, Pm = x + Kg @ (yv - mu0), Pm - Kg @ Z @ Pm
    return ll_


chk_p = unpack(np.array([X0_WS[n] for n in WS_MODEL_NAMES] + [np.arctanh(0.3)]), WS_R_NAMES)
cols = np.random.default_rng(0).choice(D["N"], 40, replace=False)
sub = {**D, "N": 40, **{k: D[k][:, cols] for k in ("y", "poss", "ws", "age")},
       **{k: D[k][cols] for k in ("players", "first_t", "rookie", "draft")}}
np.testing.assert_allclose(kalman(chk_p, sub), dense_loglik(chk_p, sub, range(40)), rtol=1e-9)
print("(theta, b) filter matches the dense Kalman filter")

#%%
# 10b. Fit, r profile, parameter recovery
ws_fit = fit(D, names=WS_MODEL_NAMES, x0=X0_WS)
report(ws_fit, "RAPM + WS/48 with persistent box-score gap b_i, r = 0")
P_WS = ws_fit["p"]
prof = []
for r_ in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    f_ = ws_fit if r_ == 0 else fit(D, names=WS_R_NAMES, fixed={"r_z": np.arctanh(r_)}, se=False, x0=X0_WS)
    _, ii = kalman(f_["p"], D, keep=True)
    prof.append({"r": r_, "loglik": f_["loglik"], **{k: f_["p"][k] for k in ["rho", "tau2", "sigma2", "k", "a0", "Pr", "g", "phi2"]},
                 "RAPM z autocorr": np.nan, "_inn": ii})
prof = pd.DataFrame(prof)
prof["LR vs r=0"] = 2 * (prof["loglik"] - prof["loglik"].iloc[0])

TRUE_WS = {**ws_fit["est"].to_dict(), "r_z": np.arctanh(0.3)}
rng = np.random.default_rng(3)
rec_w = []
for rep in range(3):
    syn = simulate(unpack(np.array([TRUE_WS[n] for n in WS_R_NAMES]), WS_R_NAMES), D, rng)
    f_ = fit(syn, names=WS_R_NAMES, se=(rep == 0), x0=X0_WS)
    rec_w.append(f_["est"])
    if rep == 0:
        se_w = f_["se"]
rec_w = pd.DataFrame(rec_w)
print("\nRecovery (WS model, true r = 0.3 i.e. r_z = 0.310):")
print(pd.DataFrame({"true": pd.Series(TRUE_WS), "mean_est": rec_w.mean(), "sd_est": rec_w.std(),
                    "se_rep0": se_w, "(mean-true)/se": (rec_w.mean() - pd.Series(TRUE_WS)) / se_w}).round(3).to_string())

#%%
# 10c. Parameters and in-sample diagnostics. Lag-1 autocorrelation of one-step errors within player: a correct
# filter has serially uncorrelated innovations; |x| > 0.03 is about 2 SE.
def lag_corr(inn_, col):
    x_ = inn_[["t", "i", col]].dropna()
    z_ = x_.merge(x_.assign(t=x_["t"] + 1).rename(columns={col: "prev"}), on=["t", "i"])
    return z_[col].corr(z_["prev"])


prof["RAPM z autocorr"] = [lag_corr(ii, "z") for ii in prof["_inn"]]
prof["WS z autocorr"] = [lag_corr(ii, "ws_z") for ii in prof["_inn"]]
print("\nProfile over r (error correlation of RAPM and WS within a season):")
print(prof.drop(columns="_inn").round(3).to_string(index=False))
# r decision rule (user-approved): free r only if peaked (LR > 4), recovered, AND autocorrelations stay < 0.03
P_WS_R3 = fit(D, names=WS_R_NAMES, fixed={"r_z": np.arctanh(0.3)}, se=False, x0=X0_WS)["p"]

KEYW = ["c", "rho", "b1", "b2", "tau2", "sigma2", "k", "a0", "a1", "Pr", "mv", "Pv", "m", "g", "om", "phi2", "r"]
print("\nParameters (theta in RAPM points in both models):")
print(pd.DataFrame({"RAPM only": {k: P_.get(k, np.nan) for k in KEYW}, "WS r=0": {k: P_WS[k] for k in KEYW},
                    "WS r=0.3": {k: P_WS_R3[k] for k in KEYW}}).round(3).to_string())

diag = {}
for name, p_ in [("RAPM only", P_), ("WS r=0", P_WS), ("WS r=0.3", P_WS_R3)]:
    _, ii = kalman(p_, D, keep=True)
    zb = ii.groupby(pd.cut(ii["poss"], [0, 300, 1000, 3000, 4500, 8000]), observed=True)["z"].mean()
    diag[name] = {"RAPM z lag-1 autocorr": lag_corr(ii, "z"),
                  "WS z lag-1 autocorr": lag_corr(ii, "ws_z") if "ws_z" in ii else np.nan,
                  "median filtered sd, first season": np.sqrt(ii.loc[ii["years_in"] == 0, "filt_var"]).median(),
                  "median filtered sd, 3rd season": np.sqrt(ii.loc[ii["years_in"] == 2, "filt_var"]).median(),
                  **{f"mean RAPM z, poss {b}": v for b, v in zb.items()}}
print("\nIn-sample diagnostics:")
print(pd.DataFrame(diag).round(3).to_string())

#%%
# 10d. Out of sample, expanding window: one-step forecasts for players observed in t and t+1
def mask_after(d, h):
    keep_ = np.arange(d["T"])[:, None] <= h
    return {**d, "y": np.where(keep_, d["y"], np.nan), "ws": np.where(keep_, d["ws"], np.nan)}


OOS_MODELS = {"RAPM only": (NAMES, None, None), "WS r=0": (WS_MODEL_NAMES, None, X0_WS),
              "WS r=0.3": (WS_R_NAMES, {"r_z": np.arctanh(0.3)}, X0_WS)}
rows = []
for t in range(MIN_TRAIN - 1, D["T"] - 1):
    for name, (names_, fx, x0_) in OOS_MODELS.items():
        pt = fit(mask_after(D, t), names=names_, fixed=fx, se=False, x0=x0_)["p"]
        _, it = kalman(pt, mask_after(D, t + 1), keep=True)
        rows.append(it[(it["t"] == t + 1) & ~it["first_obs"]].assign(model=name))
    print("done fold", SEASONS[t + 1])
oos_w = pd.concat(rows, ignore_index=True)


def oos_metrics(y_, mu_, F_):
    z_ = (y_ - mu_) / np.sqrt(F_)
    return pd.Series({"n": len(y_), "RMSE": np.sqrt(((y_ - mu_) ** 2).mean()),
                      "log score": stats.norm.logpdf(y_, mu_, np.sqrt(F_)).mean(),
                      **{f"cover{int(c * 100)}": (np.abs(z_) <= stats.norm.ppf(0.5 + c / 2)).mean()
                         for c in (0.5, 0.8, 0.9, 0.95)},
                      "mean z": z_.mean(), "var z": z_.var(), "KS p (PIT)": stats.kstest(stats.norm.cdf(z_), "uniform").pvalue})


print("\nOut-of-sample one-step RAPM forecasts:")
print(oos_w.groupby("model").apply(lambda g: oos_metrics(g["y"], g["pred_y"], g["F"])).round(3).to_string())
print("\nSame, poss > 2500:")
print(oos_w[oos_w["poss"] > 2500].groupby("model").apply(lambda g: oos_metrics(g["y"], g["pred_y"], g["F"])).round(3).to_string())
oos_w["z"] = (oos_w["y"] - oos_w["pred_y"]) / np.sqrt(oos_w["F"])
print("\nMean RAPM z by possessions (out of sample):")
print(oos_w.groupby(["model", pd.cut(oos_w["poss"], [0, 300, 1000, 3000, 4500, 8000])], observed=True)["z"]
      .mean().unstack().round(2).to_string())
wz = oos_w[oos_w["model"].str.startswith("WS")].dropna(subset=["ws"])
print("\nWS model's own out-of-sample WS/48 forecasts (calibration check, not a model comparison):")
print(wz.groupby("model").apply(lambda g: oos_metrics(g["ws"], g["pred_ws"], g["F_ws"])).round(3).to_string())

#%%
# 10e. Selection check with WS: minutes follow perceived talent (eta = 2, as section 5). Same synthetic leagues
# fitted with and without WS. Hypothesis: WS is not ridge-shrunk, so low-minute bad rookies are visible.
rng = np.random.default_rng(17)
sel_w = []
for rep in range(4):
    syn = simulate_selected(P_WS, D, 2.0, rng)
    for name, names_, x0_ in [("RAPM only", NAMES, None), ("WS r=0", WS_MODEL_NAMES, X0_WS)]:
        fs = fit(syn, names=names_, se=False, x0=x0_)["p"]
        sel_w.append({"model": name, **{k: fs[k] - P_WS[k] for k in ["rho", "tau2", "a0", "a1", "Pr", "mv", "Pv"]}})
print("\nSelection check (eta = 2, 4 reps): mean naive-fit bias (estimate - truth), truth = WS fit")
print(pd.DataFrame(sel_w).groupby("model").mean().round(3).to_string())

#%%
# 10f. Sensitivity to BOX_MIN_POSS
sens = {}
for mp_ in [0, 50, 150]:
    f_ = ws_fit if mp_ == BOX_MIN_POSS else fit(make_arrays(df, len(SEASONS), box_min_poss=mp_), names=WS_MODEL_NAMES, se=False, x0=X0_WS)
    sens[f"BOX_MIN_POSS={mp_}"] = {k: f_["p"][k] for k in ["rho", "tau2", "a0", "a1", "Pr", "g", "m", "om", "phi2"]}
print("\nSensitivity to the box-score possessions cutoff:")
print(pd.DataFrame(sens).round(3).to_string())

#%%
# 10g. Rookie prior N(a0 + a1(age-22), Pr), RAPM points in both models
def rookie_row(p_, entry_age):
    mu, sd = p_["a0"] + p_["a1"] * (entry_age - 22), np.sqrt(p_["Pr"])
    return {"mean": mu, "sd": sd, "p90": mu + 1.2816 * sd, "p99": mu + 2.3263 * sd}


priors = {"RAPM only": P_, "WS r=0": P_WS, "WS r=0.3": P_WS_R3}
if "P_BC" in globals():
    priors["RAPM only, bias-corrected eta=2"] = P_BC
rk_tab = pd.concat({age_: pd.DataFrame({n: rookie_row(p_, age_) for n, p_ in priors.items()}).T
                    for age_ in (19, 20, 22)}, names=["entry age", "model"])
print("\nRookie talent prior (RAPM points per 100 possessions):")
print(rk_tab.round(2).to_string())
print("SEs: RAPM only a0 %.3f a1 %.3f log_Pr %.3f | WS a0 %.3f a1 %.3f log_Pr %.3f" % (
    main["se"]["a0"], main["se"]["a1"], main["se"]["log_Pr"], ws_fit["se"]["a0"], ws_fit["se"]["a1"], ws_fit["se"]["log_Pr"]))

grid_ = np.linspace(-9, 7, 400)
dens = pd.concat([pd.DataFrame({"theta": grid_, "model": n,
                                "density": stats.norm.pdf(grid_, rookie_row(p_, 20)["mean"], rookie_row(p_, 20)["sd"])})
                  for n, p_ in priors.items() if n != "WS r=0.3"])
(ggplot(dens, aes("theta", "density", color="model")) + geom_line(size=1)
 + labs(x="Rookie talent theta (RAPM points per 100 possessions)", y="Density", color="",
        title="Rookie talent prior at entry age 20") + theme_bw()
 + theme(figure_size=(9, 5.5), legend_position="bottom")
 ).save(WS_DIR / "3_rookie_prior.png", dpi=150, verbose=False)

#%%
# 10h. Attenuation plots, three seasons ahead (same segments as section 9's 8_attenuation_3_ahead.png)
# WS model: start from the filtered joint posterior of (theta, b) at t, propagate theta, then draw RAPM and WS
# at the actual possessions of t+3. In-sample parameters, as in section 9.
WS_COL = "#2a9d55"
_, inn_ws = kalman(P_WS, D, keep=True)
filt_ws = {(D["players"][i], t): (m_, b_, v_, vb_, vc_) for t, i, m_, b_, v_, vb_, vc_
           in inn_ws[["t", "i", "filt_theta", "filt_b", "filt_var", "filt_Pb", "filt_Pc"]].itertuples(index=False)}
pidx = {p_: i for i, p_ in enumerate(D["players"])}


def iterate_ws(starts, seg, p, R):
    """Returns RAPM and WS draws (R, n, K) from the WS model, started at the filtered (theta, b) at t."""
    n, K = seg["age"].shape
    st = np.array([filt_ws[k] for k in starts])
    L11 = np.sqrt(st[:, 2])
    L21 = st[:, 4] / L11
    L22 = np.sqrt(np.maximum(st[:, 3] - L21 ** 2, 0))
    z1, z2 = rng.standard_normal((R, n)), rng.standard_normal((R, n))
    th, bb_ = st[:, 0] + L11 * z1, st[:, 1] + L21 * z1 + L22 * z2
    out_r, out_w = np.full((R, n, K), np.nan), np.full((R, n, K), np.nan)
    for s_ in range(K):
        ok = ~np.isnan(seg["age"][:, s_])
        th[:, ok] = (p["c"] + p["rho"] * th[:, ok] + age_drift(p, seg["age"][ok, s_])[None, :]
                     + rng.normal(0, np.sqrt(p["tau2"]), (R, ok.sum())))
        ps = seg["poss"][ok, s_]
        zt, zb, off, H = rapm_row(p, ps)
        u = rng.standard_normal((R, ok.sum()))
        out_r[:, ok, s_] = zt * th[:, ok] + zb * bb_[:, ok] + off + np.sqrt(H) * u
        wt, wb, wo, H2 = ws_row(p, ps)
        e = np.sqrt(H2) * (p["r"] * u + np.sqrt(1 - p["r"] ** 2) * rng.standard_normal((R, ok.sum())))
        out_w[:, ok, s_] = wt * th[:, ok] + wb * bb_[:, ok] + wo + e
    return out_r, out_w


rng = np.random.default_rng(41)
ws_r3, ws_w3 = iterate_ws(starts3, seg_3, P_WS, R_CMP)
gen_3_ws = {"State-space (RAPM only)": gen_3["State-space"], BEST_OLS: gen_3[BEST_OLS],
            "State-space (RAPM + WS)": ws_r3[:, :, 2]}
y_3 = seg_3["actual"][:, 2]
COLS_W = {"State-space (RAPM only)": MODEL_COL["State-space"], BEST_OLS: MODEL_COL[BEST_OLS],
          "State-space (RAPM + WS)": WS_COL, "Observed": OBS_C}


def attenuation_frame(start, actual, draws):
    dec = pd.qcut(start, 10, labels=False)
    out = [pd.DataFrame({"decile": np.arange(1, 11), "value": pd.Series(actual).groupby(dec).mean().to_numpy(), "what": "Observed"})]
    for m_, g_ in draws.items():
        out.append(pd.DataFrame({"decile": np.arange(1, 11), "value": pd.Series(g_.mean(0)).groupby(dec).mean().to_numpy(), "what": m_}))
    return pd.concat(out)


def attenuation_plot(frame, xlab, ylab, title, path):
    (ggplot(frame, aes("decile", "value", color="what")) + geom_line(size=1) + geom_point(size=2.5)
     + scale_color_manual(values=COLS_W) + scale_x_continuous(breaks=list(range(1, 11)))
     + labs(x=xlab, y=ylab, color="", title=title) + theme_bw()
     + theme(figure_size=(9, 5.5), legend_position="bottom")).save(path, dpi=150, verbose=False)


attenuation_plot(attenuation_frame(seg_3["start_rapm"], y_3, gen_3_ws),
                 "Decile of RAPM in season t (1 = worst, 10 = best)", "Mean RAPM in season t+3",
                 "Attenuation in RAPM: three seasons ahead, simulated forward from season t",
                 WS_DIR / "1_attenuation_3_ahead_rapm.png")

# WS units: segments where WS is observed at t and at t+3. OLS analogue on WS (lag1 + lag2 + age + poss),
# in-sample, iterated with its own draws like section 9's OLS.
ws_of = {(D["players"][i], t): D["ws"][t, i] for t, i in zip(*np.nonzero(~np.isnan(D["ws"])))}
okw = np.array([(p_, t + 3) in ws_of and (p_, t) in ws_of for p_, t in starts3])
starts_w = [k for k, o in zip(starts3, okw) if o]
seg_w = {k: (v[okw] if np.ndim(v) else v) for k, v in seg_3.items()}
ws_start = np.array([ws_of[k] for k in starts_w])
ws_actual = np.array([ws_of[(p_, t + 3)] for p_, t in starts_w])
ws_lag2 = np.array([ws_of.get((p_, t - 1), 0.0) for p_, t in starts_w])
ws_miss2 = np.array([float((p_, t - 1) not in ws_of) for p_, t in starts_w])

wp = pd.DataFrame([{"p": p_, "t": t, "ws": w} for (p_, t), w in ws_of.items()])
wp = wp.merge(df[["player_id", "t", "age", "possessions"]].rename(columns={"player_id": "p"}), on=["p", "t"])
wp = (wp.merge(wp[["p", "t", "ws", "age", "possessions"]].assign(t=wp["t"] - 1)
               .rename(columns={"ws": "ws_next", "age": "age_next", "possessions": "poss_next"}), on=["p", "t"])
        .merge(wp[["p", "t", "ws"]].assign(t=wp["t"] + 1).rename(columns={"ws": "ws_lag2"}), on=["p", "t"], how="left"))
wp["miss2"] = wp["ws_lag2"].isna().astype(float)
wp["ws_lag2"] = wp["ws_lag2"].fillna(0.0)
wp["lp"] = np.log(wp["poss_next"])
WS_OLS = "OLS (WS) lag1+lag2+age+poss"
ols_ws = smf.ols("ws_next ~ (ws + ws_lag2) * lp + miss2 + I(age_next-27) + I((age_next-27)**2)", data=wp).fit()
COLS_W[WS_OLS] = MODEL_COL[BEST_OLS]

lag, lag2_, miss_ = (np.repeat(x_[None, :], R_CMP, 0).astype(float) for x_ in (ws_start, ws_lag2, ws_miss2))
for s_ in range(3):
    X_ = pd.DataFrame({"ws": lag.ravel(), "ws_lag2": lag2_.ravel(), "miss2": miss_.ravel(),
                       "age_next": np.tile(seg_w["age"][:, s_], R_CMP), "lp": np.tile(np.log(seg_w["poss"][:, s_]), R_CMP)})
    draw = ols_ws.predict(X_).to_numpy().reshape(R_CMP, -1) + rng.normal(0, np.sqrt(ols_ws.scale), lag.shape)
    lag2_, miss_, lag = lag, np.zeros_like(miss_), draw
attenuation_plot(attenuation_frame(ws_start, ws_actual, {"State-space (RAPM + WS)": ws_w3[:, okw, 2], WS_OLS: lag}),
                 "Decile of WS/48 x 100 in season t (1 = worst, 10 = best)", "Mean WS/48 x 100 in season t+3",
                 "Attenuation in WS/48: three seasons ahead, simulated forward from season t",
                 WS_DIR / "2_attenuation_3_ahead_ws.png")

att_tab = {}
for name, (start, actual, draws) in {"RAPM": (seg_3["start_rapm"], y_3, gen_3_ws),
                                     "WS": (ws_start, ws_actual, {"State-space (RAPM + WS)": ws_w3[:, okw, 2], WS_OLS: lag})}.items():
    top_, bot_ = start >= np.quantile(start, 0.9), start <= np.quantile(start, 0.1)
    for m_, g_ in draws.items():
        mu = g_.mean(0)
        att_tab[(name, m_)] = {"n": len(actual), "RMSE": np.sqrt(((actual - mu) ** 2).mean()),
                               "bias top decile": (actual[top_] - mu[top_]).mean(),
                               "bias bottom decile": (actual[bot_] - mu[bot_]).mean(),
                               "p99 draws": np.quantile(g_, 0.99), "p99 actual": np.quantile(actual, 0.99)}
print("\nThree seasons ahead (positive bias = model too pessimistic):")
print(pd.DataFrame(att_tab).T.round(3).to_string())
print("Figures in", WS_DIR.resolve())


#%%
# ================= 11. ALL THREE MEASUREMENTS: RAPM + BPM + WS/48 =================
# Needs sections 2 (P_), 4 (MIN_TRAIN), 8a (P_BC), 9 (seg_3, starts3, gen_3, iterate_ss, MODEL_COL, OBS_C, R_CMP,
# BEST_OLS) and 10 (mask_after, oos_metrics, lag_corr, rookie_row, WS_DIR, P_WS).
# RAPM stays the anchor (theta in RAPM points). Each box score has its own persistent gap; the gaps are correlated
# with each other, and so are the two box scores' season errors (same box score underneath; user-approved):
#     RAPM_t = s*theta_t + s*u_t,                    u ~ N(0, sigma2/poss)
#     BPM_t  = m_b + g_b*theta_t + bB_i + eB_t,      eB ~ N(0, om_b/poss)
#     WS_t   = m_w + g_w*theta_t + bW_i + eW_t,      eW ~ N(0, om_w/poss),  corr(eB, eW) = q
#     (bB_i, bW_i) ~ N(0, [[phi_b, rb*sqrt(phi_b phi_w)], [., phi_w]]), constant per player, independent of theta.
#     corr(u, eB) = corr(u, eW) = 0 (r = 0, see section 10).
# State (theta, bB, bW); a measurement missing in a season is dropped from that season's update.
# kalman3 uses BPM only if "g_b" is in p and WS only if "g_w" is in p, so RAPM+BPM, RAPM+WS and RAPM+both run
# through the same code. (The RAPM-only model stays on kalman() above.)
CORE_X0 = {k: X0[k] for k in NAMES}
# Section 12 adds a player random effect mu_i (permanent level, variance smu2) as a 4th state component. Without
# "smu2" in p, mu is identically 0 and kalman3 / simulate3 are the section-11 models.
BPM3 = ["m_b", "g_b", "log_om_b", "log_phi_b"]
WS3 = ["m_w", "g_w", "log_om_w", "log_phi_w"]
BOTH3 = BPM3 + WS3 + ["rb_z", "q_z"]
X0_3 = {**CORE_X0, "m_b": -0.75, "g_b": 0.9, "log_om_b": np.log(2650), "log_phi_b": np.log(1.0),
        "m_w": 8.7, "g_w": 1.8, "log_om_w": np.log(15000), "log_phi_w": np.log(7.0),
        "rb_z": np.arctanh(0.5), "q_z": np.arctanh(0.7), "log_smu2": np.log(1.0)}
NAMES3 = {"RAPM+BPM": NAMES + BPM3, "RAPM+WS": NAMES + WS3, "RAPM+BPM+WS": NAMES + BOTH3}


def unpack3(x, names):
    p = unpack(x, names)
    p["rb"] = np.tanh(p["rb_z"]) if "rb_z" in p else 0.0
    p["q"] = np.tanh(p["q_z"]) if "q_z" in p else 0.0
    return p


def kalman3(p, d, keep=False):
    """Log-likelihood of the multi-measurement model (batched matrix Kalman filter).
    State (theta, mu, bB, bW): talent, permanent level (section 12; 0 unless "smu2" in p), BPM gap, WS gap.
    theta_{t+1} = c + rho*theta_t + (1-rho)*mu + drift(age) + w."""
    N, T = d["N"], d["T"]
    use = [("rapm", True), ("bpm", "g_b" in p), ("ws", "g_w" in p)]
    smu2 = p.get("smu2", 0.0)
    phi_b, phi_w = p.get("phi_b", 0.0), p.get("phi_w", 0.0)
    x = np.zeros((N, 4))
    P = np.zeros((N, 4, 4))
    Tm = np.eye(4)
    Tm[0, 0], Tm[0, 1] = p["rho"], 1 - p["rho"]
    Pb0 = np.array([[phi_b, p["rb"] * np.sqrt(phi_b * phi_w)], [p["rb"] * np.sqrt(phi_b * phi_w), phi_w]])
    ll, rows = 0.0, []
    for t in range(T):
        age = d["age"][t]
        old = d["first_t"] < t
        x[old, 0] = p["c"] + p["rho"] * x[old, 0] + (1 - p["rho"]) * x[old, 1] + age_drift(p, age[old])
        P[old] = Tm @ P[old] @ Tm.T
        P[old, 0, 0] += p["tau2"]

        new = d["first_t"] == t
        rk, vt = new & d["rookie"], new & ~d["rookie"]
        x[new] = 0.0
        P[new] = 0.0
        x[rk, 0] = p["a0"] + p["a1"] * (age[rk] - 22)
        x[vt, 0] = p["mv"]
        P[rk, 0, 0] = p["Pr"] + smu2
        P[vt, 0, 0] = p["Pv"] + smu2
        P[new, 0, 1] = P[new, 1, 0] = P[new, 1, 1] = smu2           # theta_0 = prior mean + mu + x_0
        P[np.ix_(new, [2, 3], [2, 3])] = Pb0

        obs = np.flatnonzero(~np.isnan(d["y"][t]))
        poss = d["poss"][t, obs]
        s_ = poss / (poss + p["k"])
        Y = np.column_stack([d["y"][t, obs], d["bpm"][t, obs], d["ws"][t, obs]])
        avail = ~np.isnan(Y) & np.array([u_ for _, u_ in use])[None, :]
        Zall = np.zeros((len(obs), 3, 4))
        Zall[:, 0, 0] = s_
        if "g_b" in p:
            Zall[:, 1, 0], Zall[:, 1, 2] = p["g_b"], 1.0
        if "g_w" in p:
            Zall[:, 2, 0], Zall[:, 2, 3] = p["g_w"], 1.0
        off = np.column_stack([np.zeros(len(obs)), np.full(len(obs), p.get("m_b", 0.0)), np.full(len(obs), p.get("m_w", 0.0))])
        Hd = np.column_stack([p["sigma2"] * s_ ** 2 / poss, p.get("om_b", 1.0) / poss, p.get("om_w", 1.0) / poss])
        Rall = np.zeros((len(obs), 3, 3))
        Rall[:, [0, 1, 2], [0, 1, 2]] = Hd
        Rall[:, 1, 2] = Rall[:, 2, 1] = p["q"] * np.sqrt(Hd[:, 1] * Hd[:, 2])
        if keep:
            xp, Pp = x[obs].copy(), P[obs].copy()
            pred = np.einsum("nij,nj->ni", Zall, xp) + off
            Fm = np.einsum("nij,njk,nlk->nil", Zall, Pp, Zall) + Rall
            sd = np.sqrt(np.stack([Fm[:, j, j] for j in range(3)], 1))
            z_ = np.where(avail, (Y - pred) / sd, np.nan)
            rows.append(pd.DataFrame({"t": t, "i": obs, "y": Y[:, 0], "pred_y": pred[:, 0], "F": Fm[:, 0, 0],
                                      "poss": poss, "age": age[obs], "first_obs": new[obs], "rookie": d["rookie"][obs],
                                      "years_in": t - d["first_t"][obs], "pred_theta": xp[:, 0], "pred_var": Pp[:, 0, 0],
                                      "z": z_[:, 0], "bpm_z": z_[:, 1], "ws_z": z_[:, 2]}))
        for pat in np.unique(avail, axis=0):               # same measurements available -> one batched update
            grp = np.flatnonzero((avail == pat).all(1))
            js = np.flatnonzero(pat)
            ii = obs[grp]
            Z = Zall[grp][:, js, :]
            R = Rall[grp][:, js][:, :, js]
            v = Y[grp][:, js] - np.einsum("nij,nj->ni", Z, x[ii]) - off[grp][:, js]
            ZP = np.einsum("nij,njk->nik", Z, P[ii])
            F = np.einsum("nik,nlk->nil", ZP, Z) + R
            Finv = np.linalg.inv(F)
            _, logdet = np.linalg.slogdet(F)
            ll += -0.5 * np.sum(len(js) * np.log(2 * np.pi) + logdet + np.einsum("ni,nij,nj->n", v, Finv, v))
            K = np.einsum("nki,nkj->nij", ZP, Finv)          # P Z' F^-1 (P symmetric)
            x[ii] += np.einsum("nij,nj->ni", K, v)
            P[ii] -= np.einsum("nij,njk->nik", K, ZP)
        if keep:
            rows[-1]["filt_theta"], rows[-1]["filt_var"] = x[obs, 0], P[obs, 0, 0]
            rows[-1]["filt_mu"], rows[-1]["filt_vmu"], rows[-1]["filt_cmu"] = x[obs, 1], P[obs, 1, 1], P[obs, 0, 1]
    if keep:
        return ll, pd.concat(rows, ignore_index=True)
    return ll


def fit3(d, names, se=True, fixed=None):
    """MLE for kalman3 models. fixed: dict of parameters held at a value (e.g. {"log_smu2": ...} for a profile)."""
    fixed = fixed or {}
    free = [n for n in names if n not in fixed]
    allnames = free + list(fixed)

    def negll(x_):
        val = -kalman3(unpack3(np.r_[x_, list(fixed.values())], allnames), d)
        return val if np.isfinite(val) else 1e12

    res = minimize(negll, np.array([X0_3[n] for n in free]), method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 50000})
    res = minimize(negll, res.x, method="Nelder-Mead", options={"maxiter": 30000, "xatol": 1e-6, "fatol": 1e-6})
    out = {"est": pd.Series(res.x, index=free), "loglik": -res.fun,
           "p": unpack3(np.r_[res.x, list(fixed.values())], allnames), "converged": res.success}
    if se:
        out["se"] = pd.Series(np.sqrt(np.diag(np.linalg.inv(approx_hess3(res.x, negll)))), index=free)
    return out


def simulate3(p, d, rng):
    """Synthetic RAPM (and BPM / WS where the model uses them) on the real panel structure, with the permanent
    level mu if "smu2" in p."""
    N, T = d["N"], d["T"]
    phi_b, phi_w = p.get("phi_b", 0.0), p.get("phi_w", 0.0)
    e1, e2 = rng.standard_normal(N), rng.standard_normal(N)
    bias = np.column_stack([np.sqrt(phi_b) * e1, np.sqrt(phi_w) * (p["rb"] * e1 + np.sqrt(1 - p["rb"] ** 2) * e2)])
    mu = np.sqrt(p["smu2"]) * rng.standard_normal(N) if "smu2" in p else np.zeros(N)
    theta = np.zeros(N)
    y, bp, ws_ = (np.full((T, N), np.nan) for _ in range(3))
    for t in range(T):
        age = d["age"][t]
        old = d["first_t"] < t
        theta[old] = (p["c"] + p["rho"] * theta[old] + (1 - p["rho"]) * mu[old] + age_drift(p, age[old])
                      + rng.normal(0, np.sqrt(p["tau2"]), old.sum()))
        new = d["first_t"] == t
        rk, vt = new & d["rookie"], new & ~d["rookie"]
        theta[rk] = p["a0"] + p["a1"] * (age[rk] - 22) + mu[rk] + rng.normal(0, np.sqrt(p["Pr"]), rk.sum())
        theta[vt] = p["mv"] + mu[vt] + rng.normal(0, np.sqrt(p["Pv"]), vt.sum())
        obs = ~np.isnan(d["y"][t])
        poss = d["poss"][t, obs]
        s_ = poss / (poss + p["k"])
        y[t, obs] = s_ * theta[obs] + s_ * np.sqrt(p["sigma2"] / poss) * rng.standard_normal(obs.sum())
        if "g_b" in p or "g_w" in p:
            u1, u2 = rng.standard_normal(obs.sum()), rng.standard_normal(obs.sum())
            if "g_b" in p:
                eb = np.sqrt(p["om_b"] / poss) * u1
                bp[t, obs] = np.where(np.isnan(d["bpm"][t, obs]), np.nan, p["m_b"] + p["g_b"] * theta[obs] + bias[obs, 0] + eb)
            if "g_w" in p:
                ew = np.sqrt(p["om_w"] / poss) * (p["q"] * u1 + np.sqrt(1 - p["q"] ** 2) * u2)
                ws_[t, obs] = np.where(np.isnan(d["ws"][t, obs]), np.nan, p["m_w"] + p["g_w"] * theta[obs] + bias[obs, 1] + ew)
    return {**d, "y": y, "bpm": bp, "ws": ws_}


# 11a. Checks: (i) RAPM+WS through kalman3 = kalman() WS model; (ii) 3-measurement filter = dense filter
p_ws3 = {**P_WS, "m_w": P_WS["m"], "g_w": P_WS["g"], "om_w": P_WS["om"], "phi_w": P_WS["phi2"], "rb": 0.0, "q": 0.0}
for k_ in ("m", "g", "om", "phi2"):
    p_ws3.pop(k_)
np.testing.assert_allclose(kalman3(p_ws3, D), kalman(P_WS, D), rtol=1e-9)


def dense3(p, d, cols):
    """Reference filter, one player at a time with full matrices, state (theta, mu, bB, bW)."""
    ll_ = 0.0
    smu2, phi_b, phi_w = p.get("smu2", 0.0), p.get("phi_b", 0.0), p.get("phi_w", 0.0)
    Sb = np.array([[phi_b, p["rb"] * np.sqrt(phi_b * phi_w)], [p["rb"] * np.sqrt(phi_b * phi_w), phi_w]])
    Tm = np.eye(4)
    Tm[0, 0], Tm[0, 1] = p["rho"], 1 - p["rho"]
    for i in cols:
        xx = None
        for t in range(d["first_t"][i], d["T"]):
            age_ = d["age"][t, i]
            if xx is None:
                xx = np.array([p["a0"] + p["a1"] * (age_ - 22) if d["rookie"][i] else p["mv"], 0.0, 0.0, 0.0])
                Pm = np.zeros((4, 4))
                Pm[0, 0] = (p["Pr"] if d["rookie"][i] else p["Pv"]) + smu2
                Pm[0, 1] = Pm[1, 0] = Pm[1, 1] = smu2
                Pm[2:, 2:] = Sb
            else:
                xx = Tm @ xx + np.array([p["c"] + age_drift(p, np.array([age_]))[0], 0, 0, 0])
                Pm = Tm @ Pm @ Tm.T + np.diag([p["tau2"], 0.0, 0.0, 0.0])
            if np.isnan(d["y"][t, i]):
                continue
            n_ = d["poss"][t, i]
            s_ = n_ / (n_ + p["k"])
            Z = np.array([[s_, 0, 0, 0], [p.get("g_b", 0.0), 0, 1, 0], [p.get("g_w", 0.0), 0, 0, 1]])
            off_ = np.array([0.0, p.get("m_b", 0.0), p.get("m_w", 0.0)])
            h = np.array([p["sigma2"] * s_ ** 2 / n_, p.get("om_b", 1.0) / n_, p.get("om_w", 1.0) / n_])
            R = np.diag(h)
            R[1, 2] = R[2, 1] = p["q"] * np.sqrt(h[1] * h[2])
            yy = np.array([d["y"][t, i], d["bpm"][t, i] if "g_b" in p else np.nan, d["ws"][t, i] if "g_w" in p else np.nan])
            js = np.flatnonzero(~np.isnan(yy))
            Z, off_, R, yy = Z[js], off_[js], R[np.ix_(js, js)], yy[js]
            Fm = Z @ Pm @ Z.T + R
            ll_ += stats.multivariate_normal.logpdf(yy, Z @ xx + off_, Fm)
            Kg = Pm @ Z.T @ np.linalg.inv(Fm)
            xx, Pm = xx + Kg @ (yy - Z @ xx - off_), Pm - Kg @ Z @ Pm
    return ll_


chk3 = unpack3(np.array([X0_3[n] for n in NAMES + BOTH3]), NAMES + BOTH3)
sub3 = {**D, "N": 40, **{k: D[k][:, cols] for k in ("y", "poss", "ws", "bpm", "age")},
        **{k: D[k][cols] for k in ("players", "first_t", "rookie", "draft")}}
np.testing.assert_allclose(kalman3(chk3, sub3), dense3(chk3, sub3, range(40)), rtol=1e-9)
print("kalman3 checks passed (matches the RAPM+WS model and the dense filter)")

#%%
# 11b. Fits, recovery of the two new correlations
fits3 = {name: fit3(D, nm) for name, nm in NAMES3.items()}
for name, f_ in fits3.items():
    report(f_, name)
P3 = {name: f_["p"] for name, f_ in fits3.items()}
rng = np.random.default_rng(5)
rec3 = []
for rep in range(2):
    syn = simulate3(P3["RAPM+BPM+WS"], D, rng)
    rec3.append(fit3(syn, NAMES3["RAPM+BPM+WS"], se=False)["est"])
tru3 = fits3["RAPM+BPM+WS"]["est"]
print("\nRecovery, RAPM+BPM+WS (2 reps):")
print(pd.DataFrame({"true": tru3, "mean_est": pd.DataFrame(rec3).mean(),
                    "(mean-true)/se": (pd.DataFrame(rec3).mean() - tru3) / fits3["RAPM+BPM+WS"]["se"]}).round(3).to_string())

KEY3 = ["rho", "tau2", "sigma2", "k", "a0", "a1", "Pr", "mv", "Pv", "m_b", "g_b", "om_b", "phi_b", "m_w", "g_w", "om_w", "phi_w", "rb", "q"]
print("\nParameters (theta in RAPM points):")
print(pd.DataFrame({"RAPM only": {k: P_.get(k, np.nan) for k in KEY3},
                    **{n: {k: p_.get(k, np.nan) for k in KEY3} for n, p_ in P3.items()}}).round(3).to_string())

diag3 = {}
for name, p_ in [("RAPM only", P_)] + list(P3.items()):
    ii = kalman(p_, D, keep=True)[1] if name == "RAPM only" else kalman3(p_, D, keep=True)[1]
    diag3[name] = {"RAPM z autocorr": lag_corr(ii, "z"),
                   "BPM z autocorr": lag_corr(ii, "bpm_z") if "bpm_z" in ii and ii["bpm_z"].notna().any() else np.nan,
                   "WS z autocorr": lag_corr(ii, "ws_z") if "ws_z" in ii and ii["ws_z"].notna().any() else np.nan,
                   "median filtered sd, first season": np.sqrt(ii.loc[ii["years_in"] == 0, "filt_var"]).median(),
                   "median filtered sd, 3rd season": np.sqrt(ii.loc[ii["years_in"] == 2, "filt_var"]).median()}
print("\nIn-sample diagnostics (|autocorr| > 0.03 is about 2 SE):")
print(pd.DataFrame(diag3).round(3).to_string())

#%%
# 11c. Out of sample, expanding window: one-step RAPM forecasts (same folds as section 10)
def mask3(d, h):
    keep_ = np.arange(d["T"])[:, None] <= h
    return {**d, **{k: np.where(keep_, d[k], np.nan) for k in ("y", "ws", "bpm")}}


rows = []
theta_next = {}             # (model, t+1) -> belief entering season t+1 (data and parameters up to t), for 11f
for t in range(MIN_TRAIN - 1, D["T"] - 1):
    pt = fit(mask3(D, t), se=False)["p"]
    it = kalman(pt, mask3(D, t + 1), keep=True)[1]
    rows.append(it[(it["t"] == t + 1) & ~it["first_obs"]].assign(model="RAPM only"))
    theta_next[("RAPM only", t + 1)] = it.loc[it["t"] == t + 1, ["i", "pred_theta"]]
    for name, nm in NAMES3.items():
        pt = fit3(mask3(D, t), nm, se=False)["p"]
        it = kalman3(pt, mask3(D, t + 1), keep=True)[1]
        rows.append(it[(it["t"] == t + 1) & ~it["first_obs"]].assign(model=name))
        theta_next[(name, t + 1)] = it.loc[it["t"] == t + 1, ["i", "pred_theta"]]
    print("done fold", SEASONS[t + 1])
oos3 = pd.concat(rows, ignore_index=True)
print("\nOut-of-sample one-step RAPM forecasts:")
print(oos3.groupby("model").apply(lambda g: oos_metrics(g["y"], g["pred_y"], g["F"])).round(3).to_string())
print("\nSame, poss > 2500:")
print(oos3[oos3["poss"] > 2500].groupby("model").apply(lambda g: oos_metrics(g["y"], g["pred_y"], g["F"])).round(3).to_string())
oos3["zz"] = (oos3["y"] - oos3["pred_y"]) / np.sqrt(oos3["F"])
print("\nMean RAPM z by possessions (out of sample):")
print(oos3.groupby(["model", pd.cut(oos3["poss"], [0, 300, 1000, 3000, 4500, 8000])], observed=True)["zz"]
      .mean().unstack().round(2).to_string())

#%%
# 11d. Three seasons ahead (RAPM units, same segments as section 9) and rookie prior
# RAPM does not load on the box-score gaps, so each model's RAPM draws only need its filtered theta at t.
rng = np.random.default_rng(43)
gen3 = {"State-space (RAPM only)": gen_3["State-space"], BEST_OLS: gen_3[BEST_OLS]}
for name, p_ in P3.items():
    ii = kalman3(p_, D, keep=True)[1]
    fk = {(D["players"][i], t): (m_, v_) for t, i, m_, v_ in ii[["t", "i", "filt_theta", "filt_var"]].itertuples(index=False)}
    seg_m = {**seg_3, "m0": np.array([fk[k][0] for k in starts3]), "v0": np.array([fk[k][1] for k in starts3])}
    gen3[f"State-space ({name})"] = iterate_ss(seg_m, p_, R_CMP)[:, :, 2]
COLS3 = {"State-space (RAPM only)": MODEL_COL["State-space"], BEST_OLS: MODEL_COL[BEST_OLS], "Observed": OBS_C,
         "State-space (RAPM+BPM)": "#9b59b6", "State-space (RAPM+WS)": "#2a9d55", "State-space (RAPM+BPM+WS)": "#c0392b"}
att3 = attenuation_frame(seg_3["start_rapm"], y_3, gen3)
(ggplot(att3, aes("decile", "value", color="what")) + geom_line(size=1) + geom_point(size=2.5)
 + scale_color_manual(values=COLS3) + scale_x_continuous(breaks=list(range(1, 11)))
 + labs(x="Decile of RAPM in season t (1 = worst, 10 = best)", y="Mean RAPM in season t+3", color="",
        title="Attenuation in RAPM: three seasons ahead, all measurement sets") + theme_bw()
 + theme(figure_size=(10, 6), legend_position="bottom")
 ).save(WS_DIR / "4_attenuation_3_ahead_all.png", dpi=150, verbose=False)
start = seg_3["start_rapm"]
top_, bot_ = start >= np.quantile(start, 0.9), start <= np.quantile(start, 0.1)
print(f"\nThree seasons ahead, RAPM (actual p99 {np.quantile(y_3, .99):.2f}; positive bias = too pessimistic):")
print(pd.DataFrame({m_: {"RMSE": np.sqrt(((y_3 - g_.mean(0)) ** 2).mean()),
                         "bias top decile": (y_3[top_] - g_.mean(0)[top_]).mean(),
                         "bias bottom decile": (y_3[bot_] - g_.mean(0)[bot_]).mean(),
                         "p99 draws": np.quantile(g_, 0.99)} for m_, g_ in gen3.items()}).T.round(3).to_string())

priors3 = {"RAPM only": P_, **P3}
if "P_BC" in globals():
    priors3["RAPM only, bias-corrected eta=2"] = P_BC
print("\nRookie talent prior (RAPM points per 100 possessions):")
print(pd.concat({age_: pd.DataFrame({n: rookie_row(p_, age_) for n, p_ in priors3.items()}).T for age_ in (19, 20, 22)},
                names=["entry age", "model"]).round(2).to_string())
dens3 = pd.concat([pd.DataFrame({"theta": grid_, "model": n,
                                 "density": stats.norm.pdf(grid_, rookie_row(p_, 20)["mean"], rookie_row(p_, 20)["sd"])})
                   for n, p_ in priors3.items()])
(ggplot(dens3, aes("theta", "density", color="model")) + geom_line(size=1)
 + labs(x="Rookie talent theta (RAPM points per 100 possessions)", y="Density", color="",
        title="Rookie talent prior at entry age 20, all measurement sets") + theme_bw()
 + theme(figure_size=(10, 6), legend_position="bottom")
 ).save(WS_DIR / "5_rookie_prior_all.png", dpi=150, verbose=False)
print("Figures in", WS_DIR.resolve())

#%%
# 11e. Test statistics (as section 9's 3_test_statistics.png) and star trajectories, all measurement sets.
#  - One-step: out-of-sample forecasts from 11c (same test rows for every model), y_rep ~ N(forecast, F).
#  - Career continuation: from each player's first observed season, simulate the rest of his first unbroken run
#    (section 9's segments), each model started from its own filtered theta.
#  - Star trajectories: players in the top 10% of RAPM at t with seasons t..t+4 all observed, followed 4 seasons.
SS_MODELS = {"State-space (RAPM only)": P_, **{f"State-space ({n})": p_ for n, p_ in P3.items()}}


def filt_lookup(p_):
    ii = kalman(p_, D, keep=True)[1] if "g_b" not in p_ and "g_w" not in p_ else kalman3(p_, D, keep=True)[1]
    return {(D["players"][i], t): (m_, v_) for t, i, m_, v_ in ii[["t", "i", "filt_theta", "filt_var"]].itertuples(index=False)}


FILT = {name: filt_lookup(p_) for name, p_ in SS_MODELS.items()}


def seg_for(seg, starts, name):
    return {**seg, "m0": np.array([FILT[name][k][0] for k in starts]), "v0": np.array([FILT[name][k][1] for k in starts])}


rng = np.random.default_rng(47)
o3 = {m_: g_.sort_values(["t", "i"]) for m_, g_ in oos3.groupby("model")}
y_one3 = o3["RAPM only"]["y"].to_numpy()
assert all(np.allclose(g_["y"].to_numpy(), y_one3) for g_ in o3.values())
rep_one3 = {f"State-space ({m_})" if m_ != "RAPM only" else "State-space (RAPM only)":
            g_["pred_y"].to_numpy()[None, :] + np.sqrt(g_["F"].to_numpy())[None, :] * rng.standard_normal((R_CMP, len(g_)))
            for m_, g_ in o3.items()}
starts_c = list(zip(runs.index, runs["min"]))
rep_gen3 = {name: iterate_ss(seg_for(seg_c, starts_c, name), p_, R_CMP)[:, mask_c] for name, p_ in SS_MODELS.items()}

srows, sobs, ptab3 = [], [], []
for kind, y_, reps_ in [(PANELS[0], y_one3, rep_one3), (PANELS[1], y_gen, rep_gen3)]:
    for sname, fn in STATS.items():
        t_obs = fn(y_)
        sobs.append({"kind": kind, "stat": sname, "value": t_obs})
        for m_, r_ in reps_.items():
            t_rep = np.array([fn(x_) for x_ in r_])
            srows.append(pd.DataFrame({"kind": kind, "stat": sname, "model": m_, "value": t_rep}))
            ptab3.append({"kind": kind, "stat": sname, "model": m_, "P(T(y_rep) >= T(y))": (t_rep >= t_obs).mean()})
sr3, so3 = pd.concat(srows), pd.DataFrame(sobs)
for d_ in (sr3, so3):
    d_["stat"] = pd.Categorical(d_["stat"], list(STATS)); d_["kind"] = pd.Categorical(d_["kind"], PANELS)
(ggplot(sr3, aes("value", fill="model"))
 + geom_histogram(bins=25, alpha=0.45, position="identity", color="white", size=0.2)
 + geom_vline(so3, aes(xintercept="value"), color=OBS_C, size=1)
 + scale_fill_manual(values=COLS3) + facet_grid("kind ~ stat", scales="free")
 + labs(x="Statistic value", y="Replicates", fill="", title="Test statistics: replicates per model vs observed (black line)")
 + theme_bw() + theme(figure_size=(15, 6.5), legend_position="bottom")
 ).save(WS_DIR / "6_test_statistics_all.png", dpi=150, verbose=False)
print("\nP(T(y_rep) >= T(y)) by model (near 0 or 1 = misfit):")
print(pd.DataFrame(ptab3).pivot_table(index=["kind", "stat"], columns="model", values="P(T(y_rep) >= T(y))",
                                      observed=True).round(2).to_string())

H_TRAJ = 4
starts4 = [(p_, t) for (p_, t) in obs_key if all((p_, t + s_) in obs_key for s_ in range(1, H_TRAJ + 1))]
seg_4 = make_segments(starts4, [H_TRAJ] * len(starts4))
top4 = seg_4["start_rapm"] >= np.quantile(seg_4["start_rapm"], 0.9)
traj = [pd.DataFrame({"season": np.arange(H_TRAJ + 1), "what": "Observed",
                      "value": np.r_[seg_4["start_rapm"][top4].mean(), seg_4["actual"][top4].mean(0)]})]
for name, p_ in SS_MODELS.items():
    sim = iterate_ss(seg_for(seg_4, starts4, name), p_, R_CMP)
    traj.append(pd.DataFrame({"season": np.arange(H_TRAJ + 1), "what": name,
                              "value": np.r_[seg_4["start_rapm"][top4].mean(), sim[:, top4].mean((0, 1))]}))
traj = pd.concat(traj)
print(f"\nStars (top 10% of RAPM at t, n = {top4.sum()}), mean RAPM by season after t:")
print(traj.pivot(index="what", columns="season", values="value").round(2).to_string())
(ggplot(traj, aes("season", "value", color="what")) + geom_line(size=1) + geom_point(size=2.5)
 + scale_color_manual(values=COLS3)
 + labs(x="Seasons after season t", y="Mean RAPM", color="",
        title=f"Top 10% in season t, followed forward (n = {top4.sum()})") + theme_bw()
 + theme(figure_size=(9, 5.5), legend_position="bottom")
 ).save(WS_DIR / "7_star_trajectory_all.png", dpi=150, verbose=False)

# Stars in terms of theta. Same top-10% group. For each model:
#  - "estimated": the filtered theta in each season (the model's belief about theta using data up to that season);
#  - "forecast from t": E[theta_{t+h} | data up to t], the mean recursion of the transition from the filtered theta.
# If the model is right, the two agree on average (the forecast is the expectation of later beliefs). A forecast
# below the estimated path = the model expects stars to fade faster than its own later estimates say (attenuation
# in theta units, independent of how theta maps into RAPM or WS).
ages4 = seg_4["age"]
ages0 = np.array([obs_key[k][1] for k in starts4])
th_rows = []
for name, p_ in SS_MODELS.items():
    ii = kalman(p_, D, keep=True)[1] if name == "State-space (RAPM only)" else kalman3(p_, D, keep=True)[1]
    fk = {(D["players"][i], t): m_ for t, i, m_ in ii[["t", "i", "filt_theta"]].itertuples(index=False)}
    est = np.array([[fk[(p0, t0 + h)] for h in range(H_TRAJ + 1)] for p0, t0 in starts4])
    fc = np.empty_like(est)
    fc[:, 0] = est[:, 0]
    for h in range(1, H_TRAJ + 1):
        fc[:, h] = p_["c"] + p_["rho"] * fc[:, h - 1] + age_drift(p_, ages4[:, h - 1])
    for kind, arr in [("estimated (data up to that season)", est), ("forecast from season t", fc)]:
        th_rows.append(pd.DataFrame({"season": np.arange(H_TRAJ + 1), "what": name, "kind": kind,
                                     "value": arr[top4].mean(0)}))
th_traj = pd.concat(th_rows)
print("\nStars, mean theta by season after t (RAPM points):")
print(th_traj.pivot_table(index=["what", "kind"], columns="season", values="value").round(2).to_string())
(ggplot(th_traj, aes("season", "value", color="what", linetype="kind")) + geom_line(size=1) + geom_point(size=2)
 + scale_color_manual(values=COLS3)
 + labs(x="Seasons after season t", y="Mean theta (RAPM points)", color="", linetype="",
        title=f"Top 10% of RAPM in season t: theta estimated vs forecast (n = {top4.sum()})") + theme_bw()
 + theme(figure_size=(10, 6.5), legend_position="bottom", legend_box="vertical")
 ).save(WS_DIR / "8_star_trajectory_theta.png", dpi=150, verbose=False)

#%%
# 11f. EXTERNAL TEST: actual game results in an unseen season. For every game of season t+1, predicted margin =
# sum over stints of (sum of home theta - sum of away theta) * possessions / 100, with each player's theta belief
# entering t+1 from data AND parameters up to t (11c folds; entrants get the entry prior). Actual lineups are given
# (both models get the same minutes). Game results of t+1 enter neither theta nor the parameters.
# Benchmark: last season's raw RAPM summed the same way (FLAG: players without a last season count as 0).
# Metrics: correlation and R^2 with the actual margin; calibration slope of actual ~ intercept + pred (slope 1 =
# theta has the right scale; intercept = home court). Also by team-season (mean margin per game).
stints = pd.read_parquet("../data/processed/stints.parquet")
stints = stints[(stints["home_poss"] + stints["away_poss"]) > 0]
mins_g = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("../data/raw/season_minute_files/*.parquet"))])
mins_g["game_id"] = mins_g["game_id"].astype(int)                 # stored as '0020601221'; stints use 20601221
team_of_g = mins_g.drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])["team"]
pid = pd.Index(D["players"])


def game_metrics(g, models):
    out = {}
    for m_ in models:
        fit_ = smf.ols("actual ~ x", data=pd.DataFrame({"actual": g["actual"], "x": g[m_]})).fit()
        out[m_] = {"n": len(g), "corr": np.corrcoef(g["actual"], g[m_])[0, 1], "R2": fit_.rsquared,
                   "slope": fit_.params["x"], "slope se": fit_.bse["x"], "intercept (home court)": fit_.params["Intercept"],
                   "RMSE": np.sqrt(fit_.mse_resid)}
    return pd.DataFrame(out).T


def game_test(theta_next, models):
    """Out-of-sample game and team-season tables for the given models (keys of theta_next), plus the naive
    last-season-RAPM benchmark."""
    g_rows = []
    for t1 in range(MIN_TRAIN, D["T"]):
        st = stints[stints["season"] == SEASONS[t1]]
        home, away = np.stack(st["home_ids"].to_numpy()), np.stack(st["away_ids"].to_numpy())
        hi, ai = pid.get_indexer(home.ravel()).reshape(home.shape), pid.get_indexer(away.ravel()).reshape(away.shape)
        poss = (st["home_poss"] + st["away_poss"]).to_numpy() / 2
        base = pd.DataFrame({"game_id": st["game_id"].to_numpy(), "actual": (st["home_pts"] - st["away_pts"]).to_numpy(),
                             "first_home": home[:, 0], "first_away": away[:, 0]})
        raw = np.zeros(D["N"])
        ok_ = ~np.isnan(D["y"][t1 - 1])
        raw[ok_] = D["y"][t1 - 1][ok_]
        vecs = {"Naive: last-season RAPM": raw}
        for m_ in models:
            b_ = theta_next[(m_, t1)]
            v_ = np.full(D["N"], np.nan)
            v_[b_["i"].to_numpy()] = b_["pred_theta"].to_numpy()
            vecs[m_] = v_
        for m_, v_ in vecs.items():
            assert (hi >= 0).all() and (ai >= 0).all() and not np.isnan(v_[hi]).any() and not np.isnan(v_[ai]).any(), m_
            base[m_] = (v_[hi].sum(1) - v_[ai].sum(1)) * poss / 100
        gm = base.groupby("game_id").agg({"actual": "sum", "first_home": "first", "first_away": "first",
                                          **{m_: "sum" for m_ in vecs}}).reset_index()
        gm["season"] = SEASONS[t1]
        g_rows.append(gm)
    games_ = pd.concat(g_rows, ignore_index=True)
    games_["home_team"] = [team_of_g.get((g_, p_), np.nan) for g_, p_ in zip(games_["game_id"], games_["first_home"])]
    games_["away_team"] = [team_of_g.get((g_, p_), np.nan) for g_, p_ in zip(games_["game_id"], games_["first_away"])]
    gm_models = ["Naive: last-season RAPM"] + list(models)
    # Team-season: each game counts for both teams (home margin for the home team, minus it for the away team)
    cols_ = ["actual"] + gm_models
    both = pd.concat([games_[["season", "home_team"] + cols_].rename(columns={"home_team": "team"}),
                      games_[["season", "away_team"] + cols_].rename(columns={"away_team": "team"})
                      .assign(**{c_: -games_[c_] for c_ in cols_})])
    assert both["team"].notna().all()
    team_season_ = both.groupby(["season", "team"])[cols_].mean().reset_index()
    print(f"\nGame results, out of sample ({games_['season'].nunique()} seasons, {len(games_)} games):")
    print(game_metrics(games_, gm_models).round(3).to_string())
    print(f"\nTeam-seasons, out of sample (mean margin per game, {len(team_season_)} team-seasons):")
    print(game_metrics(team_season_, gm_models).drop(columns="intercept (home court)").round(3).to_string())
    return games_, team_season_


games, team_season = game_test(theta_next, ["RAPM only"] + list(NAMES3))


#%%
# ================= 12. PLAYER RANDOM EFFECT (permanent level mu_i) =================
# Every model so far under-predicts how long stars stay good (section 11e: the theta forecast falls below the
# model's own later estimates). One AR(1) with a common rho makes everyone revert to the same age path. Here each
# player reverts toward his OWN level:
#     theta_{t+1} = c + rho*theta_t + (1-rho)*mu_i + drift(age) + w,      mu_i ~ N(0, smu2), constant
#     entry: theta_0 = prior mean + mu_i + x_0, x_0 ~ N(0, Pr) (rookies) or N(0, Pv) (2006-07 incumbents)
# ASSUMPTIONS (flagged): mu has mean 0, is independent of the BPM gap, has the same variance for rookies and
# incumbents, and does not depend on age. One new parameter; smu2 = 0 is the section 10/11 model (boundary: LR test
# with the 50:50 chi2 mixture). Still linear Gaussian, so the Kalman filter is exact. WS dropped (section 11f).
# Needs sections 2, 9, 10 and 11.
RE_DIR = FIG_DIR / "random_effect"
RE_DIR.mkdir(parents=True, exist_ok=True)
RE_NAMES = {"RAPM only + RE": NAMES + ["log_smu2"], "RAPM+BPM + RE": NAMES + BPM3 + ["log_smu2"]}


def as3(p_):
    return {**p_, "rb": p_.get("rb", 0.0), "q": p_.get("q", 0.0)}


# 12a. Checks: smu2 = 0 reproduces the earlier models exactly; the 4-D filter matches the dense filter
np.testing.assert_allclose(kalman3(as3(P_), D), kalman(P_, D), rtol=1e-9)
np.testing.assert_allclose(kalman3(P3["RAPM+BPM"], D), fits3["RAPM+BPM"]["loglik"], rtol=1e-9)
for nm in (NAMES + BOTH3 + ["log_smu2"], NAMES + ["log_smu2"]):
    chk_ = unpack3(np.array([X0_3[n] for n in nm]), nm)
    np.testing.assert_allclose(kalman3(chk_, sub3), dense3(chk_, sub3, range(40)), rtol=1e-9)
print("random-effect filter checks passed")

#%%
# 12b. Fits, LR tests, profile over smu2, recovery
fits12 = {name: fit3(D, nm) for name, nm in RE_NAMES.items()}
for name, f_ in fits12.items():
    report(f_, name)
P12 = {"RAPM only": as3(P_), "RAPM+BPM": P3["RAPM+BPM"], **{n: f_["p"] for n, f_ in fits12.items()}}
for name, base_ll in [("RAPM only + RE", main["loglik"]), ("RAPM+BPM + RE", fits3["RAPM+BPM"]["loglik"])]:
    lr_ = 2 * (fits12[name]["loglik"] - base_ll)
    print(f"{name}: smu2 = {fits12[name]['p']['smu2']:.3f}, LR vs smu2 = 0: {lr_:.2f}, "
          f"p (50:50 chi2 mixture) = {0.5 * stats.chi2.sf(max(lr_, 0), 1):.3g}")

prof12 = []
for name, nm in RE_NAMES.items():
    for v_ in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
        f_ = fit3(D, nm, se=False, fixed={"log_smu2": np.log(v_) if v_ > 0 else -30.0})
        prof12.append({"model": name, "smu2": v_, "loglik": f_["loglik"],
                       **{k: f_["p"][k] for k in ["rho", "tau2", "a0", "Pr", "mv", "Pv"]}})
prof12 = pd.DataFrame(prof12)
prof12["LR vs smu2=0"] = 2 * (prof12["loglik"] - prof12.groupby("model")["loglik"].transform("first"))
print("\nProfile over smu2 (how rho, tau2 and the entry variances trade off against the permanent level):")
print(prof12.round(3).to_string(index=False))

rng = np.random.default_rng(9)
rec12 = []
nm_main = RE_NAMES["RAPM+BPM + RE"]
for rep in range(3):
    f_ = fit3(simulate3(P12["RAPM+BPM + RE"], D, rng), nm_main, se=(rep == 0))
    rec12.append(f_["est"])
    if rep == 0:
        se12 = f_["se"]
tru12 = fits12["RAPM+BPM + RE"]["est"]
print("\nRecovery, RAPM+BPM + RE (3 reps):")
print(pd.DataFrame({"true": tru12, "mean_est": pd.DataFrame(rec12).mean(), "sd_est": pd.DataFrame(rec12).std(),
                    "se_rep0": se12, "(mean-true)/se": (pd.DataFrame(rec12).mean() - tru12) / se12}).round(3).to_string())

KEY12 = ["c", "rho", "tau2", "sigma2", "k", "a0", "a1", "Pr", "mv", "Pv", "smu2", "m_b", "g_b", "om_b", "phi_b"]
print("\nParameters (theta in RAPM points):")
print(pd.DataFrame({n: {k: p_.get(k, np.nan) for k in KEY12} for n, p_ in P12.items()}).round(3).to_string())

#%%
# 12c. Diagnostics. A missing random effect shows up as positive autocorrelation of one-step errors at longer lags.
# Step 0 (model-free): within-player correlation of RAPM at lags 1-5, seasons with >= 1,500 possessions on both
# sides, observed vs leagues simulated from each model on the real panel structure. AR(1) only: keeps decaying;
# random effect: levels off. FLAG: long lags exist only for long careers, which are selected on talent; the
# simulated leagues keep the real cells but not that selection, so this is indicative only.
def lag_corr_h(inn_, col, h):
    x_ = inn_[["t", "i", col]].dropna()
    z_ = x_.merge(x_.assign(t=x_["t"] + h).rename(columns={col: "prev"}), on=["t", "i"])
    return z_[col].corr(z_["prev"])


def rapm_lag_profile(y_, poss_, min_poss=1500, lags=range(1, 6)):
    ok_ = ~np.isnan(y_) & (poss_ >= min_poss)
    out = {}
    for h in lags:
        a_, b_ = y_[h:], y_[:-h]
        both_ = ok_[h:] & ok_[:-h]
        out[h] = np.corrcoef(a_[both_], b_[both_])[0, 1]
    return pd.Series(out)


INN12 = {n: (kalman(P_, D, keep=True)[1] if n == "RAPM only" else kalman3(p_, D, keep=True)[1]) for n, p_ in P12.items()}
diag12 = {}
for n, ii in INN12.items():
    diag12[n] = {**{f"RAPM z autocorr, lag {h}": lag_corr_h(ii, "z", h) for h in (1, 2, 3)},
                 "median filtered sd, first season": np.sqrt(ii.loc[ii["years_in"] == 0, "filt_var"]).median(),
                 "median filtered sd, 3rd season": np.sqrt(ii.loc[ii["years_in"] == 2, "filt_var"]).median()}
print("\nIn-sample diagnostics (|autocorr| > 0.03 is about 2 SE at lag 1; fewer pairs at longer lags):")
print(pd.DataFrame(diag12).round(3).to_string())

rng = np.random.default_rng(13)
lagtab = {"Observed": rapm_lag_profile(D["y"], D["poss"])}
for n in ["RAPM only", "RAPM only + RE", "RAPM+BPM", "RAPM+BPM + RE"]:
    lagtab[n] = pd.concat([rapm_lag_profile(simulate3(P12[n], D, rng)["y"], D["poss"]) for _ in range(20)], axis=1).mean(1)
print("\nStep 0: correlation of a player's RAPM across seasons by lag (>= 1,500 poss both seasons; models: mean of 20 leagues):")
print(pd.DataFrame(lagtab).T.round(3).to_string())

#%%
# 12d. Out of sample: one-step RAPM forecasts and the game test (same folds as 11c)
theta_next12 = {k: v for k, v in theta_next.items() if k[0] in ("RAPM only", "RAPM+BPM")}
rows = [oos3[oos3["model"].isin(["RAPM only", "RAPM+BPM"])]]
for t in range(MIN_TRAIN - 1, D["T"] - 1):
    for name, nm in RE_NAMES.items():
        pt = fit3(mask3(D, t), nm, se=False)["p"]
        it = kalman3(pt, mask3(D, t + 1), keep=True)[1]
        rows.append(it[(it["t"] == t + 1) & ~it["first_obs"]].assign(model=name))
        theta_next12[(name, t + 1)] = it.loc[it["t"] == t + 1, ["i", "pred_theta"]]
    print("done fold", SEASONS[t + 1])
oos12 = pd.concat(rows, ignore_index=True)
print("\nOut-of-sample one-step RAPM forecasts:")
print(oos12.groupby("model").apply(lambda g: oos_metrics(g["y"], g["pred_y"], g["F"])).round(3).to_string())
oos12["zz"] = (oos12["y"] - oos12["pred_y"]) / np.sqrt(oos12["F"])
print("\nMean RAPM z by possessions (out of sample):")
print(oos12.groupby(["model", pd.cut(oos12["poss"], [0, 300, 1000, 3000, 4500, 8000])], observed=True)["zz"]
      .mean().unstack().round(2).to_string())
games12, team_season12 = game_test(theta_next12, list(P12))

#%%
# 12e. Three seasons ahead, star trajectories in RAPM and in theta
COLS12 = {"State-space (RAPM only)": MODEL_COL["State-space"], "State-space (RAPM+BPM)": "#9b59b6",
          "State-space (RAPM only + RE)": "#17becf", "State-space (RAPM+BPM + RE)": "#c0392b",
          BEST_OLS: MODEL_COL[BEST_OLS], "Observed": OBS_C}
FILT12 = {n: {(D["players"][i], t): r_ for t, i, *r_ in
              ii[["t", "i", "filt_theta", "filt_var"] + (["filt_mu", "filt_vmu", "filt_cmu"] if "filt_mu" in ii else [])]
              .itertuples(index=False)} for n, ii in INN12.items()}


def seg12(seg, starts, n):
    f_ = np.array([FILT12[n][k] for k in starts])
    out = {**seg, "m0": f_[:, 0], "v0": f_[:, 1]}
    if f_.shape[1] == 5 and P12[n].get("smu2", 0) > 0:
        out.update({"mu0": f_[:, 2], "vmu": f_[:, 3], "cmu": f_[:, 4]})
    return out


rng = np.random.default_rng(53)
gen12 = {"State-space (RAPM only)": gen_3["State-space"], BEST_OLS: gen_3[BEST_OLS]}
for n, p_ in P12.items():
    if n != "RAPM only":
        gen12[f"State-space ({n})"] = iterate_ss(seg12(seg_3, starts3, n), p_, R_CMP)[:, :, 2]
(ggplot(attenuation_frame(seg_3["start_rapm"], y_3, gen12), aes("decile", "value", color="what"))
 + geom_line(size=1) + geom_point(size=2.5) + scale_color_manual(values=COLS12)
 + scale_x_continuous(breaks=list(range(1, 11)))
 + labs(x="Decile of RAPM in season t (1 = worst, 10 = best)", y="Mean RAPM in season t+3", color="",
        title="Attenuation: three seasons ahead, with and without the player random effect") + theme_bw()
 + theme(figure_size=(10, 6), legend_position="bottom")
 ).save(RE_DIR / "1_attenuation_3_ahead.png", dpi=150, verbose=False)
start = seg_3["start_rapm"]
top_, bot_ = start >= np.quantile(start, 0.9), start <= np.quantile(start, 0.1)
print(f"\nThree seasons ahead, RAPM (positive bias = too pessimistic):")
print(pd.DataFrame({m_: {"RMSE": np.sqrt(((y_3 - g_.mean(0)) ** 2).mean()),
                         "bias top decile": (y_3[top_] - g_.mean(0)[top_]).mean(),
                         "bias bottom decile": (y_3[bot_] - g_.mean(0)[bot_]).mean(),
                         "p99 draws": np.quantile(g_, 0.99)} for m_, g_ in gen12.items()}).T.round(3).to_string())

traj12 = [pd.DataFrame({"season": np.arange(H_TRAJ + 1), "what": "Observed",
                        "value": np.r_[seg_4["start_rapm"][top4].mean(), seg_4["actual"][top4].mean(0)]})]
th12 = []
for n, p_ in P12.items():
    sim = iterate_ss(seg12(seg_4, starts4, n), p_, R_CMP)
    traj12.append(pd.DataFrame({"season": np.arange(H_TRAJ + 1), "what": f"State-space ({n})",
                                "value": np.r_[seg_4["start_rapm"][top4].mean(), sim[:, top4].mean((0, 1))]}))
    f_ = np.array([[FILT12[n][(p0, t0 + h)][0] for h in range(H_TRAJ + 1)] for p0, t0 in starts4])
    mu_ = np.array([FILT12[n][k][2] if len(FILT12[n][k]) == 5 else 0.0 for k in starts4])
    fc = np.empty_like(f_)
    fc[:, 0] = f_[:, 0]
    for h in range(1, H_TRAJ + 1):
        fc[:, h] = p_["c"] + p_["rho"] * fc[:, h - 1] + (1 - p_["rho"]) * mu_ + age_drift(p_, ages4[:, h - 1])
    for kind, arr in [("estimated (data up to that season)", f_), ("forecast from season t", fc)]:
        th12.append(pd.DataFrame({"season": np.arange(H_TRAJ + 1), "what": f"State-space ({n})", "kind": kind,
                                  "value": arr[top4].mean(0)}))
traj12, th12 = pd.concat(traj12), pd.concat(th12)
print(f"\nStars (top 10% of RAPM at t, n = {top4.sum()}), mean RAPM by season after t:")
print(traj12.pivot(index="what", columns="season", values="value").round(2).to_string())
print("\nStars, mean theta by season after t (forecast below estimated = the model expects stars to fade too fast):")
print(th12.pivot_table(index=["what", "kind"], columns="season", values="value").round(2).to_string())
(ggplot(traj12, aes("season", "value", color="what")) + geom_line(size=1) + geom_point(size=2.5)
 + scale_color_manual(values=COLS12)
 + labs(x="Seasons after season t", y="Mean RAPM", color="", title=f"Top 10% in season t, followed forward (n = {top4.sum()})")
 + theme_bw() + theme(figure_size=(10, 6), legend_position="bottom")
 ).save(RE_DIR / "2_star_trajectory_rapm.png", dpi=150, verbose=False)
(ggplot(th12, aes("season", "value", color="what", linetype="kind")) + geom_line(size=1) + geom_point(size=2)
 + scale_color_manual(values=COLS12)
 + labs(x="Seasons after season t", y="Mean theta (RAPM points)", color="", linetype="",
        title=f"Top 10% of RAPM in season t: theta estimated vs forecast (n = {top4.sum()})") + theme_bw()
 + theme(figure_size=(10, 6.5), legend_position="bottom", legend_box="vertical")
 ).save(RE_DIR / "3_star_trajectory_theta.png", dpi=150, verbose=False)

#%%
# 12f. Rookie prior and projected talent at age 25 (what a pick is worth). Mean and variance recursion of the
# transition from entry, including the permanent level. INTERPRETATION for the simulation: mu_i is "potential",
# fixed at entry; draft scouting would act on mu (not wired).
def project(p_, entry_age, target=25):
    m_ = np.array([p_["a0"] + p_["a1"] * (entry_age - 22), 0.0])
    smu = p_.get("smu2", 0.0)
    V = np.array([[p_["Pr"] + smu, smu], [smu, smu]])
    Tm2 = np.array([[p_["rho"], 1 - p_["rho"]], [0.0, 1.0]])
    for age_ in range(entry_age + 1, target + 1):
        m_ = Tm2 @ m_ + np.array([p_["c"] + age_drift(p_, np.array([age_]))[0], 0.0])
        V = Tm2 @ V @ Tm2.T + np.diag([p_["tau2"], 0.0])
    return m_[0], np.sqrt(V[0, 0])


prior12 = dict(P12)
if "P_BC" in globals():
    prior12["RAPM only, bias-corrected eta=2"] = P_BC
rows_ = []
for n, p_ in prior12.items():
    for ea in (19, 20, 22):
        m0_, s0_ = p_["a0"] + p_["a1"] * (ea - 22), np.sqrt(p_["Pr"] + p_.get("smu2", 0.0))
        m25, s25 = project(p_, ea)
        rows_.append({"model": n, "entry age": ea, "entry mean": m0_, "entry sd": s0_, "entry p99": m0_ + 2.3263 * s0_,
                      "age-25 mean": m25, "age-25 sd": s25, "age-25 p90": m25 + 1.2816 * s25, "age-25 p99": m25 + 2.3263 * s25})
proj12 = pd.DataFrame(rows_)
print("\nRookie talent at entry and projected at age 25 (RAPM points; p90/p99 = the elite tail a top pick buys):")
print(proj12.set_index(["entry age", "model"]).sort_index().round(2).to_string())
dens12 = pd.concat([pd.DataFrame({"theta": grid_, "model": r_["model"],
                                  "density": stats.norm.pdf(grid_, r_["age-25 mean"], r_["age-25 sd"])})
                    for _, r_ in proj12[proj12["entry age"] == 20].iterrows()])
(ggplot(dens12, aes("theta", "density", color="model")) + geom_line(size=1)
 + labs(x="Projected talent at age 25 (RAPM points per 100 possessions)", y="Density", color="",
        title="Entrant at age 20: projected talent at age 25") + theme_bw()
 + theme(figure_size=(10, 6), legend_position="bottom")
 ).save(RE_DIR / "4_projected_talent_age25.png", dpi=150, verbose=False)

#%%
# 12g. Test statistics (one-step out of sample; career continuation), as section 9
rng = np.random.default_rng(59)
o12 = {m_: g_.sort_values(["t", "i"]) for m_, g_ in oos12.groupby("model")}
y_one12 = o12["RAPM only"]["y"].to_numpy()
assert all(np.allclose(g_["y"].to_numpy(), y_one12) for g_ in o12.values())
rep_one12 = {f"State-space ({m_})": g_["pred_y"].to_numpy()[None, :] + np.sqrt(g_["F"].to_numpy())[None, :]
             * rng.standard_normal((R_CMP, len(g_))) for m_, g_ in o12.items()}
rep_gen12 = {f"State-space ({n})": iterate_ss(seg12(seg_c, starts_c, n), p_, R_CMP)[:, mask_c] for n, p_ in P12.items()}
srows, sobs, ptab12 = [], [], []
for kind, y_, reps_ in [(PANELS[0], y_one12, rep_one12), (PANELS[1], y_gen, rep_gen12)]:
    for sname, fn in STATS.items():
        t_obs = fn(y_)
        sobs.append({"kind": kind, "stat": sname, "value": t_obs})
        for m_, r_ in reps_.items():
            t_rep = np.array([fn(x_) for x_ in r_])
            srows.append(pd.DataFrame({"kind": kind, "stat": sname, "model": m_, "value": t_rep}))
            ptab12.append({"kind": kind, "stat": sname, "model": m_, "P(T(y_rep) >= T(y))": (t_rep >= t_obs).mean()})
sr12, so12 = pd.concat(srows), pd.DataFrame(sobs)
for d_ in (sr12, so12):
    d_["stat"] = pd.Categorical(d_["stat"], list(STATS)); d_["kind"] = pd.Categorical(d_["kind"], PANELS)
(ggplot(sr12, aes("value", fill="model"))
 + geom_histogram(bins=25, alpha=0.45, position="identity", color="white", size=0.2)
 + geom_vline(so12, aes(xintercept="value"), color=OBS_C, size=1)
 + scale_fill_manual(values=COLS12) + facet_grid("kind ~ stat", scales="free")
 + labs(x="Statistic value", y="Replicates", fill="", title="Test statistics: replicates per model vs observed (black line)")
 + theme_bw() + theme(figure_size=(15, 6.5), legend_position="bottom")
 ).save(RE_DIR / "5_test_statistics.png", dpi=150, verbose=False)
print("\nP(T(y_rep) >= T(y)) by model (near 0 or 1 = misfit):")
print(pd.DataFrame(ptab12).pivot_table(index=["kind", "stat"], columns="model", values="P(T(y_rep) >= T(y))",
                                       observed=True).round(2).to_string())
print("Figures in", RE_DIR.resolve())
