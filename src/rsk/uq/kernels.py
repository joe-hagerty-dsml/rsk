"""Pure-numpy UQ kernels: Monte-Carlo convergence + global sensitivity (Sobol)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


def mc_standard_error(samples: NDArray[np.float64]) -> float:
    """Standard error of the mean (AAL) = std / sqrt(n)."""
    s = np.asarray(samples, dtype=np.float64)
    return float(s.std(ddof=1) / np.sqrt(s.size)) if s.size > 1 else 0.0


def bootstrap_ci(
    samples: NDArray[np.float64],
    statistic: Callable[[NDArray[np.float64]], float],
    *,
    n_boot: int,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Bootstrap ``(low, point, high)`` CI for a statistic of ``samples``."""
    s = np.asarray(samples, dtype=np.float64)
    if s.size == 0:
        return 0.0, 0.0, 0.0
    n = s.size
    boot = np.array([statistic(s[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(statistic(s)), float(hi)


def sobol_indices(
    model: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    bounds: NDArray[np.float64],
    *,
    n_base: int,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """First-order (Si) and total (STi) Sobol indices via Saltelli sampling.

    ``model`` maps an ``(n, d)`` array of parameter vectors to an ``(n,)`` output.
    Uses the Sobol-2007 first-order and Jansen total-order estimators. Total runs
    ``= n_base·(d+2)``.
    """
    d = bounds.shape[0]

    def _scale(m):
        return bounds[:, 0] + m * (bounds[:, 1] - bounds[:, 0])

    a = rng.random((n_base, d))
    b = rng.random((n_base, d))
    ya = model(_scale(a))
    yb = model(_scale(b))
    var = np.var(np.concatenate([ya, yb]))
    if var <= 0:
        return np.zeros(d), np.zeros(d)

    si = np.zeros(d)
    sti = np.zeros(d)
    for i in range(d):
        ab = a.copy()
        ab[:, i] = b[:, i]
        y_abi = model(_scale(ab))
        si[i] = np.mean(yb * (y_abi - ya)) / var           # first-order (Sobol 2007)
        sti[i] = 0.5 * np.mean((ya - y_abi) ** 2) / var    # total (Jansen 1999)
    return np.clip(si, 0.0, 1.0), np.clip(sti, 0.0, 1.0)
