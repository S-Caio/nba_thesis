import json
import numpy as np

def load_pmf(path):
    with open(path) as f:
        d = json.load(f)

    pmf_obj = (np.asarray(d["values"]), np.asarray(d["probs"]))
    return pmf_obj

def sample_pmf(pmf_obj, n_players, rng = None):
    rng = np.random.default_rng() if rng is None else rng

    values, probs = pmf_obj
    return rng.choice(values, size=n_players, p=probs)

