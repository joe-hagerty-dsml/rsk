"""Pure-numpy dependence kernels: spatial correlation + Gaussian-copula reorder."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_EARTH_KM = 6371.0


def haversine_km(
    lat1: NDArray[np.float64], lon1: NDArray[np.float64],
    lat2: NDArray[np.float64], lon2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Great-circle distance (km) between broadcastable lat/lon arrays."""
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = la2 - la1
    dlon = lo2 - lo1
    a = np.sin(dlat / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon / 2) ** 2
    return _EARTH_KM * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def spatial_correlation(
    lats: NDArray[np.float64], lons: NDArray[np.float64], length_km: float,
) -> NDArray[np.float64]:
    """Exponential spatial correlation matrix ``exp(-dist/length)`` (PSD)."""
    lat = np.asarray(lats, dtype=np.float64)
    lon = np.asarray(lons, dtype=np.float64)
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    return np.exp(-d / length_km)


def flat_correlation(n: int, rho: float) -> NDArray[np.float64]:
    """Equicorrelation matrix (``rho`` off-diagonal, 1 on the diagonal)."""
    c = np.full((n, n), rho, dtype=np.float64)
    np.fill_diagonal(c, 1.0)
    return c


def gaussian_copula_reorder(
    asset_samples: NDArray[np.float64],
    corr: NDArray[np.float64],
    rng: np.random.Generator,
    *,
    jitter: float = 1e-8,
) -> NDArray[np.float64]:
    """Reorder per-asset loss samples to a Gaussian copula (marginals preserved).

    Draws correlated normal scores ``Z ~ N(0, corr)`` and, per asset, permutes its
    sorted loss samples to follow ``Z``'s rank — inducing the target rank
    dependence while leaving each asset's marginal distribution unchanged.
    """
    x = np.asarray(asset_samples, dtype=np.float64)
    n_sims, n_assets = x.shape
    if n_assets == 0 or n_sims == 0:
        return x.copy()
    c = np.array(corr, dtype=np.float64)
    c[np.diag_indices_from(c)] += jitter
    try:
        chol = np.linalg.cholesky(c)
    except np.linalg.LinAlgError:  # not PSD → nearest via eigen-clip
        w, v = np.linalg.eigh(c)
        c = (v * np.clip(w, 1e-10, None)) @ v.T
        chol = np.linalg.cholesky(c + jitter * np.eye(n_assets))

    z = rng.standard_normal((n_sims, n_assets)) @ chol.T
    out = np.empty_like(x)
    for a in range(n_assets):
        ranks = np.argsort(np.argsort(z[:, a]))
        out[:, a] = np.sort(x[:, a])[ranks]
    return out
