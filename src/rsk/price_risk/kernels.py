"""Pure-numpy price-risk kernels: LMP scenarios and revenue-at-risk."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def simulate_lmp(
    mean_usd_mwh: float,
    log_sigma: float,
    n_sims: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Mean-preserving lognormal annual-average LMP scenarios."""
    mu = np.log(mean_usd_mwh) - 0.5 * log_sigma**2  # so E[LMP] = mean
    return rng.lognormal(mu, log_sigma, size=n_sims)


def annual_revenue(
    capacity_mw: float,
    capacity_factor: float,
    hours: float,
    lmp_samples: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Annual energy revenue scenarios = capacity × CF × hours × LMP."""
    return capacity_mw * capacity_factor * hours * np.asarray(lmp_samples, dtype=np.float64)


def revenue_at_risk(
    revenue_samples: NDArray[np.float64],
    alpha: float,
) -> tuple[float, float, float]:
    """Return ``(expected_revenue, downside_revenue, revenue_at_risk)``.

    Revenue-at-risk is the shortfall of the ``alpha`` downside scenario below the
    expected revenue (how much revenue is at risk in a bad price year).
    """
    r = np.asarray(revenue_samples, dtype=np.float64)
    if r.size == 0:
        return 0.0, 0.0, 0.0
    expected = float(r.mean())
    downside = float(np.percentile(r, 100.0 * alpha))
    return expected, downside, max(0.0, expected - downside)
