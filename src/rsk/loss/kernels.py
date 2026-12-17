"""Pure-numpy loss kernels: frequency, severity, and compound-Poisson simulation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def annual_event_frequency(
    mean_daily_outage: NDArray[np.float64],
    *,
    days_per_year: float = 365.0,
    cap: float = 52.0,
) -> NDArray[np.float64]:
    """Per-asset expected events/year from mean daily outage probability.

    Treats each day as an independent chance of an outage event; the annual
    Poisson rate is ``mean_daily_outage × days_per_year``, capped for stability.
    """
    lam = np.asarray(mean_daily_outage, dtype=np.float64) * days_per_year
    return np.clip(lam, 0.0, cap)


def common_frequency_factor(
    n_sims: int,
    cv: float,
    rng: np.random.Generator,
) -> NDArray[np.float64] | None:
    """A mean-one gamma multiplier per simulated year, shared by all assets.

    Gamma because a gamma-mixed Poisson is a negative binomial, which is
    the standard over-dispersed count model and has a closed-form
    variance to test against: ``Var[N] = lambda + cv^2 * lambda^2``.

    Returns ``None`` when ``cv`` is zero, so the caller can skip the
    multiply entirely and reproduce the independent-Poisson path
    bit-for-bit rather than approximately.
    """
    if cv <= 0.0:
        return None
    shape = 1.0 / (cv * cv)
    return rng.gamma(shape, 1.0 / shape, size=n_sims)


def simulate_annual_losses(
    frequency: NDArray[np.float64],
    capacity_mw: NDArray[np.float64],
    *,
    n_sims: int,
    lmp_usd_mwh: NDArray[np.float64],
    restoration_median_h: float,
    restoration_beta: float,
    restoration_max_h: float,
    repair_fixed_usd: float,
    repair_per_mw_usd: float,
    include_lost_revenue: bool,
    include_repair_cost: bool,
    rng: np.random.Generator,
    severity_cov: float = 0.0,
    common_factor: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compound-Poisson Monte Carlo of annual loss per asset.

    For each of ``n_sims`` simulated years and each asset, draws
    ``N ~ Poisson(frequency)`` events; each event's severity is
    ``capacity·duration·LMP`` (lost revenue, duration ~ lognormal) plus a repair
    cost (``fixed + per_mw·capacity``). Returns an ``(n_sims, n_assets)`` matrix
    of annual losses (USD).

    ``common_factor`` is an optional ``(n_sims,)`` mean-one multiplier on
    the frequency, **shared by every asset** - a bad year is bad for all
    of them. It is what makes assets dependent, and passing the same
    array to several calls is what makes *perils* dependent. Without it
    every asset's count is drawn independently, and a portfolio of a few
    hundred assets then diversifies away almost all of its own
    volatility, which is an artifact of the model rather than a property
    of the weather.

    Vectorized per asset over sims + total events (segment-summed), so 10k sims ×
    hundreds of assets runs in well under a second.
    """
    freq = np.asarray(frequency, dtype=np.float64)
    cap = np.nan_to_num(np.asarray(capacity_mw, dtype=np.float64), nan=0.0)
    lmp = np.broadcast_to(np.asarray(lmp_usd_mwh, dtype=np.float64), freq.shape)
    n_assets = freq.shape[0]
    losses = np.zeros((n_sims, n_assets), dtype=np.float64)
    sigma = restoration_beta
    mu = np.log(restoration_median_h)

    rate = None
    if common_factor is not None:
        rate = np.asarray(common_factor, dtype=np.float64)
        if rate.shape != (n_sims,):
            raise ValueError(
                f"common_factor must be ({n_sims},), got {rate.shape}; it is one "
                "multiplier per simulated year, shared by every asset"
            )

    for a in range(n_assets):
        # The per-year rate, which is a scalar without mixing and a vector
        # with it. numpy draws Poisson against either.
        lam = freq[a] if rate is None else freq[a] * rate
        counts = rng.poisson(lam, size=n_sims)  # events per sim-year
        total = int(counts.sum())
        if total == 0:
            continue
        # per-event severity
        sev = np.zeros(total, dtype=np.float64)
        if include_lost_revenue and cap[a] > 0:
            dur = np.minimum(rng.lognormal(mu, sigma, size=total), restoration_max_h)
            sev += cap[a] * dur * lmp[a]
        if include_repair_cost:
            sev += repair_fixed_usd + repair_per_mw_usd * cap[a]
        # secondary uncertainty: multiply each event's loss by a mean-1 gamma
        # draw (uncertainty in loss GIVEN the event) — a real cat-model feature.
        if severity_cov > 0.0:
            k = 1.0 / (severity_cov**2)
            sev = sev * rng.gamma(k, 1.0 / k, size=total)
        # segment-sum severities back into per-sim-year totals
        # boundaries: cumulative counts define which events belong to which sim
        year_of_event = np.repeat(np.arange(n_sims), counts)
        losses[:, a] = np.bincount(year_of_event, weights=sev, minlength=n_sims)
    return losses
