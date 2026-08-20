"""Pure-numpy fitting kernels: MLE for frequency + severity + goodness-of-fit."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def fit_poisson_rate(n_events: int, exposure_years: float) -> float:
    """Poisson MLE of the annual event rate = events / exposure-years."""
    return float(n_events / exposure_years) if exposure_years > 0 else 0.0


def fit_lognormal(values: NDArray[np.float64]) -> tuple[float, float]:
    """MLE lognormal fit of positive data → ``(median, beta)``.

    ``median = exp(mean(log x))`` and ``beta = std(log x)`` are the closed-form
    MLEs; ``median`` is the geometric mean, ``beta`` the log-scale dispersion.
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[x > 0]
    if x.size < 2:
        return (float(x[0]) if x.size else 0.0), 0.0
    logs = np.log(x)
    return float(np.exp(logs.mean())), float(logs.std(ddof=1))


def coefficient_of_variation(values: NDArray[np.float64]) -> float:
    """CoV = std / mean (secondary-uncertainty estimate)."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    m = x.mean() if x.size else 0.0
    return float(x.std(ddof=1) / m) if x.size > 1 and m else 0.0


def poisson_dispersion(observed_counts: NDArray[np.float64], rate: float) -> float:
    """Variance-to-mean ratio vs a Poisson (≈1 good; >1 overdispersed)."""
    c = np.asarray(observed_counts, dtype=np.float64)
    if c.size < 2 or rate <= 0:
        return 1.0
    return float(c.var() / rate)


def relative_error(modeled: float, observed: float) -> float:
    """Signed relative error ``(modeled - observed) / observed``."""
    return float((modeled - observed) / observed) if observed else 0.0
