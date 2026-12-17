#%%
import numpy as np
from plotnine import *

#%%

rng = np.random.default_rng(123)

# Ground truth under the Box-Cox reward (user choice 2026-12-17; was 6 / 0.5 / 0.7 under win_pct**kappa)
KAPPA_WINS = 2.5
PLAYOFF_BONUS = 0.15
TAX_MULTIPLIER = 0.4
