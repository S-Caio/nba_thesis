from dataclasses import dataclass, field
import numpy as np

@dataclass
class ParameterHolder:
    # Reward parameters
    # kappa_wins: float = 0.15 # Use this when reward is win-pct based
    kappa_wins: float = 4 # Use this when reward is rank-based

    playoff_bonus: float = 0.2 # Set to 1 for rank-based reward
    # Tax parameters
    tax_multiplier: float = 1 # Previously 0.01
    # tax_exponent: float = 1.5


def draw_new_parameters(seed = None):
    rng = np.random.default_rng(seed)   # seed=None -> fresh draw every call

    kappa_wins = rng.lognormal(mean=np.log(1.0), sigma=1.0)
    playoff_bonus = rng.uniform(0.0, 3.0)

    tax_multiplier = rng.lognormal(mean=np.log(1.0), sigma=1.0)   # 95% in [0.14, 7]
    # tax_exponent = rng.exponential(1)

    return ParameterHolder(
        kappa_wins=kappa_wins,
        playoff_bonus = playoff_bonus,
        tax_multiplier=tax_multiplier,
        # tax_exponent=tax_exponent
    )




    


