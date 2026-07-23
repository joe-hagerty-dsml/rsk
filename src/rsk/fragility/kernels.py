"""Pure-numpy fragility kernels.

All kernels take a hazard index in ``[0, 1]`` and return a response in
``[0, 1]``. They are monotonic non-decreasing in the index and fully
unit-testable in isolation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm


def outage_probability(
    index: NDArray[np.float64] | float,
    median: float,
    beta: float,
) -> NDArray[np.float64]:
    """Lognormal fragility CDF: ``P = Phi(ln(index / median) / beta)``.

    Index values at or below zero map to probability 0. The result is clipped
    to ``[0, 1]``.
    """
    idx = np.asarray(index, dtype=np.float64)
    out = np.zeros(idx.shape, dtype=np.float64)
    positive = idx > 0.0
    if np.any(positive):
        z = np.log(idx[positive] / median) / beta
        out[positive] = norm.cdf(z)
    return np.clip(out, 0.0, 1.0)


def piecewise_response(
    index: NDArray[np.float64] | float,
    xs: list[float],
    ys: list[float],
) -> NDArray[np.float64]:
    """Piecewise-linear interpolation of ``(xs, ys)`` clipped to ``[0, 1]``.

    ``xs`` must be sorted ascending. Values outside ``xs`` are held flat at the
    endpoints (numpy.interp default), then clipped.
    """
    idx = np.asarray(index, dtype=np.float64)
    response = np.interp(idx, xs, ys)
    return np.clip(response, 0.0, 1.0)


def derate_fraction(
    index: NDArray[np.float64] | float,
    xs: list[float],
    ys: list[float],
) -> NDArray[np.float64]:
    """Capacity derate fraction in ``[0, 1]`` (alias of :func:`piecewise_response`)."""
    return piecewise_response(index, xs, ys)


def flow_reduction(
    index: NDArray[np.float64] | float,
    xs: list[float],
    ys: list[float],
) -> NDArray[np.float64]:
    """Throughput reduction fraction in ``[0, 1]`` for gas/pipeline assets."""
    return piecewise_response(index, xs, ys)
