import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import OLSResults
from pathlib import Path
import json



class NextSeasonRAPMModel:
    """E[rapm_next | rapm_lag, age_next, draft_position] plus residual noise.

    Inputs (raw columns): rapm_lag, age_next, draft_position
    (draft_position: 1-60, 61 or "Undrafted" or NaN = undrafted).
    """
    FORMULA = ("rapm_next ~ rapm_lag + I(age_next - 27) + I((age_next - 27)**2)"
               " + I(draft_position - 30) + I((draft_position - 30)**2)")
    UNDRAFTED = 61

    def __init__(self, results, sigma):
        self.results = results
        self.sigma = float(sigma)

    @classmethod
    def fit(cls, data):
        d = cls._clean(data).dropna(subset=["rapm_next", "rapm_lag", "age_next"])
        res = smf.ols(cls.FORMULA, data=d).fit()
        sigma = np.sqrt(res.scale)           # residual SD (df-corrected)
        res.remove_data()                    # drop training data; predict() still works
        return cls(res, sigma)

    @classmethod
    def _clean(cls, X):
        X = pd.DataFrame(X).copy()
        X["age_next"] = pd.to_numeric(X["age_next"], errors="coerce")
        dp = X["draft_position"].replace("Undrafted", cls.UNDRAFTED)
        X["draft_position"] = pd.to_numeric(dp, errors="coerce").fillna(cls.UNDRAFTED)
        return X

    def predict(self, X):
        """Expected next-season RAPM."""
        return np.asarray(self.results.predict(self._clean(X)))

    def sample(self, X, random_state=None):
        """Expected value plus Normal(0, sigma) noise."""
        rng = np.random.default_rng(random_state)
        mu = self.predict(X)
        return mu + rng.normal(0.0, self.sigma, size=len(mu))

    def save(self, path):
        """Save to a folder: statsmodels results + sigma. No reference to this class."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.results.save(path / "ols_results.pickle", remove_data=True)
        (path / "meta.json").write_text(json.dumps({"sigma": self.sigma}, indent=2))

    @classmethod
    def load(cls, path):
        path = Path(path)
        results = OLSResults.load(path / "ols_results.pickle")
        sigma = json.loads((path / "meta.json").read_text())["sigma"]
        return cls(results, sigma)