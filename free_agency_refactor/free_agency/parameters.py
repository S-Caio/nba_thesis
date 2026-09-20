from dataclasses import dataclass, field
import numpy as np

@dataclass
class ParameterHolder:
    loc_multiplier_rookies : float = 0.9
    scale_multiplier_rookies: float = 1.1
    potential_scale_multiplier_rookies: float = 1.0

    playoff_bonus: float = 0.5

    season_noise_scale: float = 0.7


def draw_new_parameters(seed = None):
    rng = np.random.default_rng(seed) if seed else np.random.default_rng(18)

    loc_multiplier_rookies = rng.beta(1, 1)
    scale_multiplier_rookies = np.clip(rng.normal(1, 0.5), 0.1, 4.0)
    potential_scale_multiplier_rookies = np.clip(rng.normal(1, 0.5), 0.1, 4.0)

    playoff_bonus = rng.uniform(0.0, 1.5)

    season_noise_scale = np.clip(rng.normal(0.7, 0.25), 0.01, 4.0)

    return ParameterHolder(
        loc_multiplier_rookies = loc_multiplier_rookies,
        scale_multiplier_rookies = scale_multiplier_rookies,
        potential_scale_multiplier_rookies = potential_scale_multiplier_rookies,
        playoff_bonus = playoff_bonus,
        season_noise_scale = season_noise_scale
    )




    


