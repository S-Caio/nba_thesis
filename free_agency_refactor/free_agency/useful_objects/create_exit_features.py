import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ExitFeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw columns -> model features: theta, age_c, age_c2, collapse_years, is_rookie.

    Raw columns: theta (latent talent; in training the filtered estimate E[theta_t | RAPM up to t]),
    age ("AGE" also accepted), collapse_years, is_rookie.
    """
    AGE_CENTRE = 27   # fixed constant, same as used in CV
    FEATURES = ["theta", "age_c", "age_c2", "collapse_years", "is_rookie"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).rename(columns={"AGE": "age"})
        missing = {"theta", "age", "collapse_years", "is_rookie"} - set(X.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        out = pd.DataFrame(index=X.index)
        out["theta"] = X["theta"].astype(float)
        out["age_c"] = X["age"].astype(float) - self.AGE_CENTRE
        out["age_c2"] = out["age_c"] ** 2
        out["collapse_years"] = X["collapse_years"].astype(float)
        out["is_rookie"] = X["is_rookie"].astype(int)
        return out[self.FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.FEATURES)
