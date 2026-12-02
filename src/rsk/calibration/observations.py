"""Canonical observed-loss data + a simulator for validation.

Real experience is supplied as an **events** table — one row per observed outage
event — plus the total **exposure** (asset-years) it was drawn from. That is the
minimal information needed to fit frequency (events / exposure-years) and severity
(the distribution of per-event losses / durations).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: One row per observed outage event.
EVENT_COLUMNS = ["asset_id", "loss_usd", "outage_hours"]


def validate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Coerce/validate an observed-events frame to the canonical columns."""
    df = events.copy()
    for c in EVENT_COLUMNS:
        if c not in df.columns:
            if c == "asset_id":
                df[c] = "portfolio"
            else:
                df[c] = np.nan
    df["loss_usd"] = pd.to_numeric(df["loss_usd"], errors="coerce")
    df["outage_hours"] = pd.to_numeric(df["outage_hours"], errors="coerce")
    return df[EVENT_COLUMNS + [c for c in df.columns if c not in EVENT_COLUMNS]]


def summarize(events: pd.DataFrame, exposure_years: float) -> dict:
    """Observed summary statistics used by the fitter."""
    ev = validate_events(events)
    losses = ev["loss_usd"].dropna().to_numpy()
    durs = ev["outage_hours"].dropna().to_numpy()
    n = len(ev)
    return {
        "n_events": n,
        "exposure_years": float(exposure_years),
        "frequency": n / exposure_years if exposure_years > 0 else 0.0,
        "mean_loss": float(losses.mean()) if losses.size else 0.0,
        "loss_cov": float(losses.std() / losses.mean()) if losses.size and losses.mean() else 0.0,
        "aal": float(losses.sum() / exposure_years) if exposure_years > 0 else 0.0,
        "mean_duration_h": float(durs.mean()) if durs.size else 0.0,
    }


def simulate_events(
    *,
    frequency: float,
    exposure_years: float,
    duration_median_h: float,
    duration_beta: float,
    severity_cov: float,
    capacity_mw: float,
    lmp_usd_mwh: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate an observed-events table from KNOWN parameters (for validation)."""
    n = rng.poisson(frequency * exposure_years)
    if n == 0:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    dur = rng.lognormal(np.log(duration_median_h), duration_beta, size=n)
    mult = rng.gamma(1.0 / severity_cov**2, severity_cov**2, size=n) if severity_cov > 0 else 1.0
    loss = capacity_mw * dur * lmp_usd_mwh * mult
    return pd.DataFrame(
        {
            "asset_id": "portfolio",
            "loss_usd": loss,
            "outage_hours": dur,
        }
    )
