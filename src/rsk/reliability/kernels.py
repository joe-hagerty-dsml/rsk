"""Pure-numpy reliability kernels: unserved energy and its cost."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def unserved_energy_mwh(
    load_not_served_mw: NDArray[np.float64],
    hours: float,
) -> NDArray[np.float64]:
    """Convert a load-not-served power (MW) to energy (MWh) over ``hours``."""
    return np.clip(np.asarray(load_not_served_mw, dtype=np.float64), 0.0, None) * hours


def reliability_cost(
    unserved_mwh: NDArray[np.float64],
    voll_usd_mwh: float,
) -> NDArray[np.float64]:
    """Cost of unserved energy at the value of lost load ($)."""
    return np.asarray(unserved_mwh, dtype=np.float64) * voll_usd_mwh
