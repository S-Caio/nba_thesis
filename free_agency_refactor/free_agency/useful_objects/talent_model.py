"""
State-space talent model (initial_code/models/state_space_rating.py, STATE_SPACE_RECORD.md) in the simulation.

    Transition:  theta' = c + rho*theta + b1*(age'-27) + b2*(age'-27)^2 + w,   w ~ N(0, tau2)
                 (age' = the new season's age, as in the fitted filter)
    Measurement: RAPM = s*theta + s*u,  s = poss/(poss+k),  u ~ N(0, sigma2/poss)
    Entry:       rookies  theta ~ N(a0 + a1*(age-22), Pr)
                 initial veterans theta ~ N(mv, Pv)

True talent theta drives the simulation. What teams (agents) see is a BELIEF: the Kalman mean and variance of
theta given the RAPM the league has simulated for the player, the same filter used to fit the model.
"""
import json
from pathlib import Path

import numpy as np

PARAMS_PATH = Path(__file__).resolve().parent.parent / "samplers" / "talent_model" / "state_space_params.json"
with open(PARAMS_PATH) as f:
    P = json.load(f)


def age_drift(age):
    return P["b1"] * (age - 27) + P["b2"] * (age - 27) ** 2


def evolve(theta, age_new, rng):
    """One season of true talent development, at the new season's age."""
    return P["c"] + P["rho"] * theta + age_drift(age_new) + rng.normal(0.0, np.sqrt(P["tau2"]), np.shape(theta))


def predict_belief(m, var, age_new):
    """Kalman prediction step: the belief carried into the new season."""
    return P["c"] + P["rho"] * m + age_drift(age_new), P["rho"] ** 2 * var + P["tau2"]


def measure_and_update(theta, m, var, poss, rng):
    """Simulate one season of RAPM from true talent and possessions, then the Kalman update of the belief.
    Only call for players with poss > 0."""
    s = poss / (poss + P["k"])
    rapm = s * theta + s * rng.normal(0.0, np.sqrt(P["sigma2"] / poss))
    F = s ** 2 * var + P["sigma2"] * s ** 2 / poss
    gain = var * s / F
    return m + gain * (rapm - s * m), var - gain * s * var, rapm


def rookie_prior_mean(ages):
    return P["a0"] + P["a1"] * (np.asarray(ages, dtype=float) - 22)


def sample_rookies(ages, rng):
    """True talent of new entrants (age-only prior) and their belief: the prior itself (no NBA history)."""
    mean = rookie_prior_mean(ages)
    theta = mean + rng.normal(0.0, np.sqrt(P["Pr"]), len(mean))
    return theta, mean, np.full(len(mean), P["Pr"])


def sample_vets(n, rng):
    """True talent of the initial league's veterans and a warm-start belief.
    HEURISTIC: the belief is drawn as if the league had already watched each veteran for years, with posterior
    variance P0 (median filtered variance of established veterans in the data). With r = 1 - P0/Pv,
    m = mv + r*(theta - mv) + sqrt(r*P0)*z gives var(m) = Pv - P0 and theta | m ~ N(m, P0)."""
    theta = P["mv"] + rng.normal(0.0, np.sqrt(P["Pv"]), n)
    P0 = P["P0_vet_belief"]
    r = 1.0 - P0 / P["Pv"]
    m = P["mv"] + r * (theta - P["mv"]) + np.sqrt(r * P0) * rng.normal(0.0, 1.0, n)
    return theta, m, np.full(n, P0)
