from dataclasses import dataclass, field
import numpy as np

@dataclass
class ParameterHolder:
    # Fixed defaults = centres of the priors in draw_new_parameters (2026-12-17, with the Box-Cox reward).
    # Reward: ((2w)^kappa - 1) / (2 kappa) + playoff_bonus * 1[playoffs] - tax_multiplier * luxury tax ($100M).
    # Units: one reward unit = one unit of win pct at .500, so a playoff bonus b is worth 82 b wins to a .500 team.
    kappa_wins: float = 1.0       # linear in win pct
    playoff_bonus: float = 0.33   # ~27 wins at .500 (mean of Beta(1, 2))
    tax_multiplier: float = 1.0   # the NBA tax at face value ($10M of tax ~ 8 wins at .500)


def draw_new_parameters(seed = None):
    # NOTE: training_utils/nn.py (scale_structural_params) scales observed parameters to these priors.
    # Change it too if a prior changes.
    rng = np.random.default_rng(seed)   # seed=None -> fresh draw every call

    # Priors (user decisions 2026-12-17). No truncation on kappa: P(kappa < -2) = 2.3%; reward_func floors win pct.
    kappa_wins = rng.normal(1.0, 1.5)                                  # 95% in [-1.9, 3.9]; centred on linear
    playoff_bonus = rng.beta(1.0, 2.0)                                 # mean 0.33 (27 wins), 95% in [0.01, 0.84]
    tax_multiplier = rng.lognormal(mean=np.log(1.0), sigma=0.5)        # 95% in [0.38, 2.7]

    return ParameterHolder(
        kappa_wins=kappa_wins,
        playoff_bonus = playoff_bonus,
        tax_multiplier=tax_multiplier,
        # tax_exponent=tax_exponent
    )




    


