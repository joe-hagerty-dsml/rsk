"""Pure-numpy actuarial metrics over an annual-loss sample distribution.

All functions take a 1-D array of simulated annual losses (one per simulated
year) and return standard catastrophe/risk metrics.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def aal(samples: NDArray[np.float64]) -> float:
    """Average Annual Loss (the distribution mean)."""
    s = np.asarray(samples, dtype=np.float64)
    return float(s.mean()) if s.size else 0.0


def return_period_loss(
    samples: NDArray[np.float64],
    return_periods: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Loss at each return period T = the ``1 − 1/T`` quantile of the loss dist.

    A T-year loss is exceeded with probability ``1/T`` in any year.
    """
    s = np.asarray(samples, dtype=np.float64)
    rp = np.asarray(return_periods, dtype=np.float64)
    if s.size == 0:
        return np.zeros_like(rp)
    q = np.clip(100.0 * (1.0 - 1.0 / rp), 0.0, 100.0)
    return np.percentile(s, q)


def pml(samples: NDArray[np.float64], return_period: float = 250.0) -> float:
    """Probable Maximum Loss at a return period (default 250-year)."""
    return float(return_period_loss(samples, np.array([return_period]))[0])


def exceedance_curve(
    samples: NDArray[np.float64],
    n_points: int = 200,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The full exceedance-probability curve.

    Returns ``(loss_levels, exceedance_prob)`` where ``exceedance_prob[i]`` is the
    annual probability of a loss ≥ ``loss_levels[i]`` (descending-sorted samples,
    empirical survival function).
    """
    s = np.sort(np.asarray(samples, dtype=np.float64))[::-1]
    n = s.size
    if n == 0:
        return np.zeros(0), np.zeros(0)
    ep = (np.arange(1, n + 1)) / n
    if n > n_points:  # thin to n_points for a compact curve
        idx = np.linspace(0, n - 1, n_points).astype(int)
        return s[idx], ep[idx]
    return s, ep


def value_at_risk(samples: NDArray[np.float64], alpha: float = 0.99) -> float:
    """Value-at-Risk: the ``alpha`` quantile of the annual-loss distribution."""
    s = np.asarray(samples, dtype=np.float64)
    return float(np.percentile(s, 100.0 * alpha)) if s.size else 0.0


def tail_value_at_risk(samples: NDArray[np.float64], alpha: float = 0.99) -> float:
    """Tail VaR (expected shortfall): mean loss in the worst ``1−alpha`` tail."""
    s = np.asarray(samples, dtype=np.float64)
    if s.size == 0:
        return 0.0
    var = np.percentile(s, 100.0 * alpha)
    tail = s[s >= var]
    return float(tail.mean()) if tail.size else float(var)
