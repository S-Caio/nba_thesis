import numpy as np
import pandas as pd
import joblib
from .constants import BELIEF, AGE, CONTRACT_LEN, IS_ROOKIE, SEASON_POSS
import os
from pathlib import Path




_EXIT_DIR = Path(__file__).resolve().parent / "samplers" / "player_exit_model"
_exit_model = joblib.load(_EXIT_DIR / "player_exit_model.joblib")
_exit_builder = joblib.load(_EXIT_DIR / "exit_feature_builder.joblib")


def exit_risk(players: np.ndarray) -> np.ndarray:
    """P(this is the player's last NBA season), one value per row of state.players.
    Uses the league's BELIEF, as the model was fit: on filtered theta (E[theta | RAPM up to this season]), CENTRED on
    the season's possession-weighted mean belief over players who played (initial_code/processing/build_exit_table.py,
    theta_c). Call it after player_lifecycle.observe_season and before possessions are reset, so the belief includes
    the season just played and SEASON_POSS holds this season's possessions. Since 2026-12-13 the model also uses
    those possessions (linear, thousands): benching a player raises his exit risk.
    Scoring on true theta instead made exits select too hard on talent and the league's talent drift
    upward over the episode (ENV_RECORD section 9)."""
    poss = players[:, SEASON_POSS]
    played = poss > 0
    league_mean = np.average(players[played, BELIEF], weights=poss[played])
    # HEURISTIC (user decision, 2026-12-11): players unsigned all season (the unsigned_headroom pool) are scored with
    # collapse_years = 1, the closest value in the data's range (1-5). The exit model was fit only on players who
    # played, so these players (no contract, no possessions, belief not updated this season) are an extrapolation.
    raw = pd.DataFrame({
        "theta": players[:, BELIEF] - league_mean,
        # MODELLING ASSUMPTION (user decision 2026-12-13, ENV_RECORD section 12): players unsigned all season are scored
        # with possessions = 0, i.e. no team wanting a player for a season makes his exit very likely (risk ~0.7).
        "possessions": poss,
        "AGE": players[:, AGE],
        "collapse_years": np.maximum(players[:, CONTRACT_LEN], 1),
        "is_rookie": players[:, IS_ROOKIE].astype(int),
    })
    return _exit_model.predict_proba(_exit_builder.transform(raw))[:, 1]

# def retirement_risk(age, k = 2.5):
#     return np.exp((age - 35) / k)

def evolve_func(rating, age):
    z = -0.005 * (age - 27) ** 3
    # rating += np.random.normal(z, 0.1 * (rating + 0.001))
    rating += np.random.normal(z, 0.5)
    return rating

def evolve_v2(rating, age, potential, noise_scale=0.14):
    if age < 27:
        drift = 0.015 * (27 - age) + 0.03 * (potential - 1.0)      # up to +0.12 log-units at 19, tapering to 0 at 27
    else:
        drift = -0.02 * (age - 27)      # increasingly negative post-peak
    noise = np.random.standard_normal() * noise_scale
    return rating * np.exp(drift + noise)

def evolve_v4(rating, age, potential, kappa=0.35, sigma=0.14, df=4):
    x = np.log(rating)
    target = np.log(age_curve(age)) + np.log(potential)   # this player's own expected level
    x_new = x + kappa * (target - x) + np.random.standard_normal() * sigma
    return np.exp(x_new)

def age_curve(age):
    if age < 27:
        return 2.0 * np.exp(-0.03 * (27 - age))
    return 2.0 * np.exp(-0.03 * (age - 27))

WIN_PCT_FLOOR = 1 / 82   # GUARD (2026-12-17): for kappa < 0 the Box-Cox win reward -> -inf as win pct -> 0


def reward_func(win_pct, made_playoffs, playoff_bonus, kappa):
    """Season reward before the tax: Box-Cox win term + playoff bonus (user decision 2026-12-17; was win_pct**kappa).

    win term = ((2w)^kappa - 1) / (2 kappa). It is 0 with slope 1 at w = .500 for every kappa, which sets the reward's
    scale: one unit = one unit of win pct at the .500 margin (one win = 1/82). kappa sets only the curvature (the
    value of a win at w2 relative to w1 is (w2/w1)^(kappa - 1)); kappa = 1 gives w - 0.5, kappa -> 0 gives log(2w)/2.
    GUARD: w is floored at 1/82 (one win), so a winless season stays finite for kappa < 0; for kappa > 0 the floor
    changes only a 0-82 season, negligibly."""
    log_x = np.log(2.0 * max(win_pct, WIN_PCT_FLOOR))
    # expm1(kappa log x) / kappa is (x^kappa - 1) / kappa, numerically stable near kappa = 0; the limit is log x
    win_reward = 0.5 * (np.expm1(kappa * log_x) / kappa if kappa != 0 else log_x)
    playoff_reward = playoff_bonus if made_playoffs else 0.0
    return win_reward + playoff_reward 

# def luxury_tax(salary, luxury_tax_threshold, parameters):
#     # Need to add repeater tax levels
#     # return parameters.tax_multiplier * (np.maximum(0, salary - luxury_tax_threshold)) ** parameters.tax_exponent
#     return (np.maximum(0, salary - luxury_tax_threshold)) ** parameters.tax_exponent


def luxury_tax(salary, luxury_tax_threshold, parameters):
    """
    Stationary NBA progressive luxury tax penalty (2011/2017 CBA brackets, no repeater).
    Exact and vectorized for any excess level (handles both scalars and NumPy arrays).
    Inputs in $1M (e.g., salary=135.0, luxury_tax_threshold=120.0); the tax is returned in $100M, the reward's scale.
    """
    excess = np.maximum(0.0, salary - luxury_tax_threshold)

    # First four $5M brackets ($0-5M: 1.50, $5-10M: 1.75, $10-15M: 2.50, $15-20M: 3.25)
    base_tax = (
        1.50 * excess
        + 0.25 * np.maximum(0.0, excess - 5.0)
        + 0.75 * np.maximum(0.0, excess - 10.0)
        + 0.75 * np.maximum(0.0, excess - 15.0)
    )

    # Beyond $20M over threshold: rate steps up by +$0.50 per $5M bracket indefinitely
    # Marginal rate starts at 3.75 for [$20M, $25M) (+0.50 over 3.25) and adds +0.50 every 5.0 units
    over_20 = np.maximum(0.0, excess - 20.0)
    k = np.floor(over_20 / 5.0)  # Number of full $5M brackets completed beyond $20M
    rem = over_20 - 5.0 * k       # Remainder in the current $5M bracket

    # Sum of k full brackets: 5 * 0.50 * (1 + 2 + ... + k) = 2.50 * k * (k + 1) / 2
    # Plus current partial bracket at incremental rate 0.50 * (k + 1)
    extra_tax = 1.25 * k * (k + 1.0) + 0.50 * (k + 1.0) * rem

    return parameters.tax_multiplier * (base_tax + extra_tax) / 100   # $1M -> $100M