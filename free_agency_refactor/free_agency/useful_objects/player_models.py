"""
Random-forest samplers for the initial endowment.

Place this next to state.py, e.g. free_agency/useful_objects/player_models.py.

Two models share the same machinery:
  * contract length : target "collapse_years"   (years remaining, incl. current, 1..5)
  * salary category : target "salary_category"  (needs the sampled collapse_years as an input)
"""
import json

import joblib
import numpy as np

UNDRAFTED_DRAFT_NUMBER = 61   # as in training


def _clean_draft_number(draft):
    """NaN / <= 0 / > 60 -> 61 (undrafted), as in training."""
    d = np.asarray(draft, dtype=float)
    return np.where(np.isnan(d) | (d <= 0) | (d > 60), UNDRAFTED_DRAFT_NUMBER, d)


def build_raw_matrix(prep, rating, age, draft_number, is_rookie, year_of_contract,
                     collapse_years=None, season=2027, missing_lag_vet=None):
    """Sim columns -> raw columns, in the order of prep["raw_cols"]."""
    rating = np.asarray(rating, dtype=float)
    age = np.asarray(age, dtype=float)
    is_rookie = np.asarray(is_rookie, dtype=float)
    n = len(rating)

    cols = {
        # rating = latent talent theta. Rookies have no NBA history, so in training their theta_pred was the
        # rookie prior mean (it does not depend on their true talent, only on age)
        "theta_pred": np.where(is_rookie == 1,
                               prep["rookie_prior"]["a0"] + prep["rookie_prior"]["a1"] * (age - 22), rating),
        "age": age,
        "is_rookie": is_rookie,
        "missing_lag_vet": np.zeros(n) if missing_lag_vet is None else np.asarray(missing_lag_vet, float),
        "season": np.full(n, season, dtype=float),
        "year_of_contract_collapse": np.clip(np.asarray(year_of_contract, dtype=float), 1, 5),
        "draft_number": _clean_draft_number(draft_number),
    }
    if collapse_years is not None:
        cols["collapse_years"] = np.asarray(collapse_years, dtype=float)

    missing = [c for c in prep["raw_cols"] if c not in cols]
    if missing:
        raise ValueError(f"This model needs {missing}; pass them to build_raw_matrix.")
    return np.column_stack([cols[c] for c in prep["raw_cols"]])


def prepare_features(X_raw, prep, scale=False):
    """Raw columns -> design matrix (identical to the training script)."""
    X = np.asarray(X_raw, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    raw_cols = prep["raw_cols"]
    if X.shape[1] != len(raw_cols):
        raise ValueError(f"Expected {len(raw_cols)} columns {raw_cols}, got {X.shape[1]}")
    if np.isnan(X).any():
        raise ValueError("X_raw contains NaN values")
    c = {name: X[:, i] for i, name in enumerate(raw_cols)}

    undrafted = (c["draft_number"] == prep["undrafted_draft_number"]).astype(float)
    feats = {
        "theta_pred": c["theta_pred"],
        "age": c["age"],
        "age_squared": c["age"] ** 2,
        "is_rookie": c["is_rookie"],
        "missing_lag_vet": c["missing_lag_vet"],
        "new_CBA": (c["season"] >= prep["new_cba_season"]).astype(float),
        "year_of_contract_collapse": c["year_of_contract_collapse"],
        "draft_number": c["draft_number"],
        "draft_number_squared": c["draft_number"] ** 2,
        "undrafted": undrafted,
        "is_rookie_undrafted": c["is_rookie"] * undrafted,
    }
    if "collapse_years" in c:
        feats["collapse_years"] = c["collapse_years"]
    out = np.column_stack([feats[n] for n in prep["design_cols"]])
    if scale:
        for name in prep["continuous_cols"]:
            j = prep["design_cols"].index(name)
            out[:, j] = (out[:, j] - prep["mean"][name]) / prep["std"][name]
    return out


class RFSampler:
    """A saved forest + its preprocessing. `.sample(...)` draws one category per player."""

    def __init__(self, rf_path, prep_path):
        self.rf = joblib.load(rf_path)
        # Small batches: one thread is faster than spinning up 500-tree parallelism,
        # and it avoids oversubscription when several envs run in parallel.
        self.rf.n_jobs = 1
        with open(rf_path + "_meta.json") as f:
            self.meta = json.load(f)
        with open(prep_path) as f:
            self.prep = json.load(f)
        # class code -> actual category value (years, or salary in sim $M)
        self.levels = np.asarray(self.meta["levels"])[np.asarray(self.rf.classes_, dtype=int)]

    def predict_proba(self, **raw):
        X = prepare_features(build_raw_matrix(self.prep, **raw), self.prep, scale=False)  # RF is unscaled
        return self.rf.predict_proba(X)

    def sample(self, rng=None, return_probs=False, **raw):
        rng = np.random.default_rng() if rng is None else rng
        probs = self.predict_proba(**raw)
        cum = probs.cumsum(axis=1)
        idx = (rng.random((len(probs), 1)) > cum).sum(axis=1).clip(max=len(self.levels) - 1)
        draws = self.levels[idx]
        return (draws, probs) if return_probs else draws