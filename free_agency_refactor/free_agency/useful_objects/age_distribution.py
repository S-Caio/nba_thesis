from pathlib import Path
import json
import numpy as np
from scipy.stats import lognorm
from scipy.optimize import minimize


class AgeDistribution:
    def __init__(self, mu, sigma, min_age=19):
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.min_age = int(min_age)

        if self.sigma <= 0:
            raise ValueError("sigma must be positive")

    @classmethod
    def fit(cls, data, min_age=19):
        data = np.asarray(data, dtype=float)
        data = data[np.isfinite(data)]

        if len(data) == 0:
            raise ValueError("No valid ages provided")
        if np.any(data < min_age):
            raise ValueError(f"All ages must be >= {min_age}")
        if np.any(data != np.round(data)):
            raise ValueError("Ages must be integers")

        data = data.astype(int)

        def neg_log_likelihood(params):
            mu, log_sigma = params
            sigma = np.exp(log_sigma)

            # Probability mass for each observed integer age
            upper = lognorm.cdf(
                data + 0.5, s=sigma, scale=np.exp(mu)
            )
            lower = lognorm.cdf(
                data - 0.5, s=sigma, scale=np.exp(mu)
            )

            # Condition on ages being >= min_age
            truncation_prob = lognorm.sf(
                min_age - 0.5,
                s=sigma,
                scale=np.exp(mu)
            )

            probs = (upper - lower) / truncation_prob

            if (
                truncation_prob <= 0
                or np.any(probs <= 0)
                or not np.all(np.isfinite(probs))
            ):
                return np.inf

            return -np.log(probs).sum()

        initial = [
            np.log(data).mean(),
            np.log(max(np.log(data).std(), 1e-3))
        ]

        result = minimize(
            neg_log_likelihood,
            initial,
            method="Nelder-Mead"
        )

        if not result.success:
            raise RuntimeError(
                f"Fit failed: {result.message}"
            )

        mu, log_sigma = result.x
        return cls(mu, np.exp(log_sigma), min_age)

    def sample(self, size=1, random_state=None):
        """Sample integer ages, including unseen ages."""
        rng = np.random.default_rng(random_state)

        # Sample from the continuous log-normal truncated at
        # min_age - 0.5, then round to the nearest integer.
        cutoff = self.min_age - 0.5

        survival_at_cutoff = lognorm.sf(
            cutoff,
            s=self.sigma,
            scale=np.exp(self.mu)
        )

        u = rng.random(size)
        x = lognorm.isf(
            survival_at_cutoff * (1 - u),
            s=self.sigma,
            scale=np.exp(self.mu)
        )

        return np.floor(x + 0.5).astype(int)

    def pmf(self, ages):
        """Return probabilities for specified integer ages."""
        ages = np.asarray(ages)
        probs = np.zeros(ages.shape, dtype=float)
        valid = ages >= self.min_age

        upper = lognorm.cdf(
            ages[valid] + 0.5,
            s=self.sigma,
            scale=np.exp(self.mu)
        )
        lower = lognorm.cdf(
            ages[valid] - 0.5,
            s=self.sigma,
            scale=np.exp(self.mu)
        )

        denominator = lognorm.sf(
            self.min_age - 0.5,
            s=self.sigma,
            scale=np.exp(self.mu)
        )

        probs[valid] = (upper - lower) / denominator
        return probs

    def save(self, path="rookie_age_distribution.json"):
        with open(path, "w") as f:
            json.dump({
                "mu": self.mu,
                "sigma": self.sigma,
                "min_age": self.min_age
            }, f, indent=2)

    @classmethod
    def load(cls, path="rookie_age_distribution.json"):
        with open(path) as f:
            params = json.load(f)

        return cls(**params)