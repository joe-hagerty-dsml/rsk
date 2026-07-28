"""Pure-numpy allocation kernels: Euler risk contributions + analytical ∂AAL.

Two families of partials that turn a loss distribution into *rates*:

- **Euler allocation** — because TVaR/VaR are homogeneous degree 1 in exposures,
  ``ρ = Σᵢ xᵢ ∂ρ/∂xᵢ``. The marginal contribution ``∂TVaRα/∂xᵢ`` is the co-TVaR
  ``E[Lᵢ | L ≥ VaRα]``, estimated straight from the tail scenarios. It is
  *coherent*: the per-asset contributions sum exactly to the portfolio TVaR.
- **Analytical ∂AAL** — the expected annual loss ``AALᵢ = λᵢ·E[Sᵢ]`` is smooth in
  the model parameters, so its partials are closed-form (no MC noise).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def euler_tvar_allocation(
    asset_samples: NDArray[np.float64], alpha: float,
) -> NDArray[np.float64]:
    """Per-asset co-TVaR ``E[Lᵢ | L_portfolio ≥ VaRα]`` (sums to portfolio TVaRα)."""
    x = np.asarray(asset_samples, dtype=np.float64)
    if x.size == 0:
        return np.zeros(x.shape[1] if x.ndim == 2 else 0)
    port = x.sum(axis=1)
    var = np.percentile(port, 100.0 * alpha)
    tail = port >= var
    if not tail.any():
        return np.zeros(x.shape[1])
    return x[tail].mean(axis=0)


def euler_var_allocation(
    asset_samples: NDArray[np.float64], alpha: float, band: float = 0.01,
) -> NDArray[np.float64]:
    """Per-asset co-VaR ``E[Lᵢ | L_portfolio ≈ VaRα]`` (mean over a quantile band)."""
    x = np.asarray(asset_samples, dtype=np.float64)
    if x.size == 0:
        return np.zeros(x.shape[1] if x.ndim == 2 else 0)
    port = x.sum(axis=1)
    lo, hi = np.percentile(port, [100.0 * (alpha - band / 2), 100.0 * (alpha + band / 2)])
    mask = (port >= lo) & (port <= hi)
    if not mask.any():
        return np.zeros(x.shape[1])
    return x[mask].mean(axis=0)


def expected_duration_h(median_hours: float, beta: float) -> float:
    """Mean of the lognormal restoration duration = median·exp(β²/2)."""
    return float(median_hours * np.exp(0.5 * beta ** 2))


def analytical_marginal_aal(
    frequency: NDArray[np.float64],
    capacity_mw: NDArray[np.float64],
    lmp_usd_mwh: NDArray[np.float64],
    *,
    e_duration_h: float,
    repair_per_mw_usd: float,
    include_lost_revenue: bool,
    include_repair_cost: bool,
) -> dict[str, NDArray[np.float64]]:
    """Closed-form per-asset AAL and its partials wrt frequency / capacity / LMP.

    ``AALᵢ = λᵢ·E[Sᵢ]`` with ``E[Sᵢ] = cap·E[dur]·LMP·[lr] + repair_per_mw·cap·[rc]``
    (fixed repair omitted from the marginals as it is exposure-invariant).
    """
    lam = np.asarray(frequency, dtype=np.float64)
    cap = np.nan_to_num(np.asarray(capacity_mw, dtype=np.float64), nan=0.0)
    lmp = np.asarray(lmp_usd_mwh, dtype=np.float64)
    lr = 1.0 if include_lost_revenue else 0.0
    rc = 1.0 if include_repair_cost else 0.0

    e_sev = lr * cap * e_duration_h * lmp + rc * repair_per_mw_usd * cap
    return {
        "aal": lam * e_sev,
        "d_frequency": e_sev,                                        # ∂AAL/∂λ
        "d_capacity": lam * (lr * e_duration_h * lmp + rc * repair_per_mw_usd),
        "d_lmp": lam * lr * cap * e_duration_h,                      # ∂AAL/∂LMP
    }
