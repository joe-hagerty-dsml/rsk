"""Pure-numpy market / economic-exposure kernels."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def energy_at_risk_mwh(
    capacity_mw: NDArray[np.float64],
    outage_probability: NDArray[np.float64],
    derate_fraction: NDArray[np.float64],
    hours_at_risk: float,
) -> NDArray[np.float64]:
    """Expected unserved/derated energy (MWh) over the exposure window.

    Combines a full-outage term and a partial-derate term on the surviving
    capacity::

        E = capacity * [P_out + (1 - P_out) * derate] * hours
    """
    cap = np.nan_to_num(np.asarray(capacity_mw, dtype=np.float64), nan=0.0)
    p = np.asarray(outage_probability, dtype=np.float64)
    d = np.asarray(derate_fraction, dtype=np.float64)
    fraction = p + (1.0 - p) * d
    return cap * np.clip(fraction, 0.0, 1.0) * hours_at_risk


def dollar_risk(
    energy_mwh: NDArray[np.float64],
    lmp_usd_mwh: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Value the energy at risk at the locational marginal price ($)."""
    e = np.asarray(energy_mwh, dtype=np.float64)
    lmp = np.asarray(lmp_usd_mwh, dtype=np.float64)
    return np.clip(e, 0.0, None) * np.clip(lmp, 0.0, None)


def reliability_score(
    outage_probability: NDArray[np.float64],
    derate_fraction: NDArray[np.float64],
    *,
    w_outage: float,
    w_derate: float,
) -> NDArray[np.float64]:
    """Blended reliability-exposure indicator in ``[0, 1]``."""
    p = np.asarray(outage_probability, dtype=np.float64)
    d = np.asarray(derate_fraction, dtype=np.float64)
    return np.clip(w_outage * p + w_derate * d, 0.0, 1.0)
