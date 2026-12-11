"""
State-space talent model (initial_code/models/state_space_re.py, STATE_SPACE_RECORD.md section 15) in the simulation.

    Transition:  theta' = c + rho*theta + (1-rho)*mu + b1*(age'-27) + b2*(age'-27)^2 + w,   w ~ N(0, tau2)
                 (age' = the new season's age, as in the fitted filter); mu is a player's permanent level
    Measurement: RAPM = s*theta + s*u,  s = poss/(poss+k),  u ~ N(0, sigma2/poss)
    Entry:       theta_0 = m_g(age) + mu + x_0,  x_0 ~ N(0, P_g),  mu ~ N(0, smu2), by group g:
                 drafted rookies     m = a0 + a1*(age-22),  P = Pr
                 undrafted entrants  m = u0 + u1*(age-22),  P = Pu      (replacement players)
                 initial veterans    m = mv,                P = Pv

True talent (theta, mu) drives the simulation. What teams (agents) see is a BELIEF: the Kalman mean and covariance of
(theta, mu) given the RAPM the league has simulated for the player, the same filter used to fit the model. A belief
is the tuple (m, mm, v, vm, cv): means of theta and mu, var theta, var mu, cov(theta, mu).
"""
import json
from pathlib import Path

import numpy as np

PARAMS_PATH = Path(__file__).resolve().parent.parent / "samplers" / "talent_model" / "state_space_params.json"
with open(PARAMS_PATH) as f:
    P = json.load(f)


def age_drift(age):
    return P["b1"] * (age - 27) + P["b2"] * (age - 27) ** 2


def mean_step(theta, mu, age_new):
    """E[theta' | theta, mu]: one season of the transition without the shock."""
    return P["c"] + P["rho"] * theta + (1 - P["rho"]) * mu + age_drift(age_new)


def evolve(theta, mu, age_new, rng):
    """One season of true talent development, at the new season's age."""
    return mean_step(theta, mu, age_new) + rng.normal(0.0, np.sqrt(P["tau2"]), np.shape(theta))


def predict_belief(m, mm, v, vm, cv, age_new):
    """Kalman prediction step: the belief carried into the new season (mu is constant)."""
    rho = P["rho"]
    v_new = rho ** 2 * v + 2 * rho * (1 - rho) * cv + (1 - rho) ** 2 * vm + P["tau2"]
    cv_new = rho * cv + (1 - rho) * vm
    return mean_step(m, mm, age_new), mm, v_new, vm, cv_new


def measure_and_update(theta, m, mm, v, vm, cv, poss, rng):
    """Simulate one season of RAPM from true talent and possessions, then the Kalman update of the belief.
    Only call for players with poss > 0. Returns the updated belief (m, mm, v, vm, cv) and the RAPM."""
    s = poss / (poss + P["k"])
    rapm = s * theta + s * rng.normal(0.0, np.sqrt(P["sigma2"] / poss))
    F = s ** 2 * v + P["sigma2"] * s ** 2 / poss
    k1, k2 = v * s / F, cv * s / F
    innov = rapm - s * m
    return (m + k1 * innov, mm + k2 * innov, v - k1 * s * v, vm - k2 * s * cv, cv - k1 * s * cv), rapm


def _entrants(prior_mean, P_g, rng):
    """True (theta, mu) of new entrants and their belief: the prior itself (no NBA history)."""
    n = len(prior_mean)
    mu = rng.normal(0.0, np.sqrt(P["smu2"]), n)
    theta = prior_mean + mu + rng.normal(0.0, np.sqrt(P_g), n)
    belief = (prior_mean.copy(), np.zeros(n), np.full(n, P_g + P["smu2"]), np.full(n, P["smu2"]),
              np.full(n, P["smu2"]))
    return theta, mu, belief


def rookie_prior_mean(ages):
    return P["a0"] + P["a1"] * (np.asarray(ages, dtype=float) - 22)


def sample_rookies(ages, rng):
    """Drafted rookies (age-only prior)."""
    return _entrants(rookie_prior_mean(ages), P["Pr"], rng)


def sample_undrafted(ages, rng):
    """Undrafted entrants, the replacement players (age-only prior)."""
    return _entrants(P["u0"] + P["u1"] * (np.asarray(ages, dtype=float) - 22), P["Pu"], rng)


def sample_vets(n, rng):
    """True (theta, mu) of the initial league's veterans and a warm-start belief.
    HEURISTIC: the belief is drawn as if the league had already watched each veteran for years: ONE pseudo-measurement
    z = theta + e, e ~ N(0, R), with R chosen so that the posterior variance of theta equals P0 (the median filtered
    variance of established veterans in the data). The belief about mu follows from the filter. With mu absent
    (smu2 = 0) this is the earlier warm start exactly."""
    mu = rng.normal(0.0, np.sqrt(P["smu2"]), n)
    theta = P["mv"] + mu + rng.normal(0.0, np.sqrt(P["Pv"]), n)
    S11, S12, S22 = P["Pv"] + P["smu2"], P["smu2"], P["smu2"]       # prior covariance of (theta, mu)
    P0 = P["P0_vet_belief"]
    R = S11 * P0 / (S11 - P0)
    z = theta + rng.normal(0.0, np.sqrt(R), n)
    g1, g2 = S11 / (S11 + R), S12 / (S11 + R)
    innov = z - P["mv"]
    belief = (P["mv"] + g1 * innov, g2 * innov, np.full(n, S11 - g1 * S11), np.full(n, S22 - g2 * S12),
              np.full(n, S12 - g1 * S12))
    return theta, mu, belief
