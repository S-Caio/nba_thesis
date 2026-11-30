import numpy as np
import pandas as pd
import joblib
from .useful_objects.rapm_model import NextSeasonRAPMModel
from .constants import RATING, AGE, CONTRACT_LEN, IS_ROOKIE
import os
from pathlib import Path


# sys.path.append("../free_agency_refactor/free_agency/samplers")
_MODEL_DIR = Path(__file__).resolve().parent / "samplers" / "next_season_rapm_model"
rapm_model = NextSeasonRAPMModel.load(_MODEL_DIR)



_EXIT_DIR = Path(__file__).resolve().parent / "samplers" / "player_exit_model"
_exit_model = joblib.load(_EXIT_DIR / "player_exit_model.joblib")
_exit_builder = joblib.load(_EXIT_DIR / "exit_feature_builder.joblib")


def exit_risk(players: np.ndarray) -> np.ndarray:
    """P(this is the player's last NBA season), one value per row of state.players."""
    raw = pd.DataFrame({
        "WOWY RAPM": players[:, RATING],
        "AGE": players[:, AGE],
        "collapse_years": players[:, CONTRACT_LEN],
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

def make_df_for_evolve(X):
    X_df = pd.DataFrame(X, columns = ["rapm_lag", "age_next", "draft_position"])
    return X_df

def evolve_v5(X):
    X_df = make_df_for_evolve(X)
    ratings = rapm_model.sample(X_df)
    return ratings

def age_curve(age):
    if age < 27:
        return 2.0 * np.exp(-0.03 * (27 - age))
    return 2.0 * np.exp(-0.03 * (age - 27))

def reward_func(position, made_playoffs, playoff_bonus, kappa = 0.15):
    position_reward = np.exp(-kappa * (position- 1))
    # win_reward = 1.0 / (1.0 + np.exp(-kappa * (win_pct - 0.5)))
    playoff_reward = playoff_bonus if made_playoffs else 0.0
    return position_reward + playoff_reward 

# def luxury_tax(salary, luxury_tax_threshold, parameters):
#     # Need to add repeater tax levels
#     # return parameters.tax_multiplier * (np.maximum(0, salary - luxury_tax_threshold)) ** parameters.tax_exponent
#     return (np.maximum(0, salary - luxury_tax_threshold)) ** parameters.tax_exponent


def luxury_tax(salary, luxury_tax_threshold, parameters):
    """
    Stationary NBA progressive luxury tax penalty (2011/2017 CBA brackets, no repeater).
    Exact and vectorized for any excess level (handles both scalars and NumPy arrays).
    Units: $1M (e.g., salary=135.0, luxury_tax_threshold=120.0).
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

    return parameters.tax_multiplier * (base_tax + extra_tax)