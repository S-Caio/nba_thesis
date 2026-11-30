from dataclasses import dataclass, field
import numpy as np

@dataclass
class ParameterHolder:
    # Reward parameters
    # kappa_wins: float = 8.0 # Use this when reward is win-pct based
    kappa_wins: float = 0.15 # Use this when reward is rank-based
    playoff_bonus: float = 1
    # Tax parameters
    tax_multiplier: float = 0.015
    # tax_exponent: float = 1.5


def draw_new_parameters(seed = None):
    rng = np.random.default_rng(seed) if seed else np.random.default_rng(18)

    kappa_wins = rng.lognormal(mean=np.log(8.0), sigma=0.5)
    playoff_bonus = rng.uniform(0.0, 10)

    tax_multiplier = rng.beta(1.5, 80)
    # tax_exponent = rng.exponential(1)

    return ParameterHolder(
        kappa_wins=kappa_wins,
        playoff_bonus = playoff_bonus,
        tax_multiplier=tax_multiplier,
        # tax_exponent=tax_exponent
    )




    


