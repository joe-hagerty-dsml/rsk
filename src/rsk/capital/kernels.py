"""Pure-numpy capital kernels over an annual-loss distribution."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _var(samples: NDArray[np.float64], alpha: float) -> float:
    return float(np.percentile(samples, 100.0 * alpha)) if samples.size else 0.0


def _tvar(samples: NDArray[np.float64], alpha: float) -> float:
    if samples.size == 0:
        return 0.0
    var = np.percentile(samples, 100.0 * alpha)
    tail = samples[samples >= var]
    return float(tail.mean()) if tail.size else float(var)


def economic_capital(
    samples: NDArray[np.float64],
    alpha: float,
    *,
    method: str = "tvar",
) -> float:
    """Economic capital = risk measure at ``alpha`` minus expected loss (AAL).

    Capital covers *unexpected* loss; the expected loss is funded by reserves.
    """
    s = np.asarray(samples, dtype=np.float64)
    if s.size == 0:
        return 0.0
    risk = _tvar(s, alpha) if method == "tvar" else _var(s, alpha)
    return max(0.0, risk - float(s.mean()))


def capital_charge(economic_capital_usd: float, cost_of_capital: float) -> float:
    """Annual cost of holding the economic capital (the risk margin)."""
    return economic_capital_usd * cost_of_capital


def return_period_loss(samples: NDArray[np.float64], return_period: float) -> float:
    """Loss at a return period = the ``1 − 1/T`` quantile."""
    s = np.asarray(samples, dtype=np.float64)
    return float(np.percentile(s, 100.0 * (1.0 - 1.0 / return_period))) if s.size else 0.0
