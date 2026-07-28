"""Configuration for the loss engine (frequency × severity → loss distribution).

A catastrophe-style financial model: each asset has an annual event *frequency*
(derived from its hazard-driven outage probability) and a per-event *severity*
in dollars (lost energy revenue over a stochastic restoration duration, plus a
repair cost). A compound-Poisson Monte Carlo aggregates these into per-asset and
portfolio annual-loss distributions.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_VERSION = "0.1.0"


class RestorationModel(BaseModel):
    """Lognormal restoration/outage duration (hours) per event."""

    median_hours: float = Field(24.0, gt=0.0, description="Median restoration hours.")
    beta: float = Field(0.6, gt=0.0, description="Lognormal dispersion (log-std).")
    max_hours: float = Field(720.0, gt=0.0, description="Cap on a single event's duration.")


class RepairCostModel(BaseModel):
    """Direct repair/crew cost per event: a fixed component + a per-MW component.

    Defaults are modest (crew/dispatch scale) so severity is dominated by lost
    energy revenue. Raise ``per_mw_usd`` toward replacement scale for hazards
    that physically destroy equipment (e.g. severe ice/wind on lines).
    """

    fixed_usd: float = Field(5_000.0, ge=0.0, description="Fixed $ per event.")
    per_mw_usd: float = Field(0.0, ge=0.0, description="$ per MW of asset capacity.")


class LossConfig(BaseModel):
    """Root config for the loss Monte Carlo."""

    n_sims: int = Field(10_000, ge=100, description="Simulated years.")
    seed: int = Field(20260707, description="RNG seed for reproducibility.")
    lmp_usd_mwh: float = Field(
        40.0, gt=0.0, description="Fallback energy price for lost-revenue severity.",
    )
    default_capacity_mw: float = Field(
        30.0, gt=0.0, description="Capacity for assets lacking one (lines/substations).",
    )
    frequency_cap_per_year: float = Field(
        52.0, gt=0.0, description="Cap on an asset's annual event frequency.",
    )
    frequency_scale: float = Field(
        1.0, ge=0.0,
        description="Multiplier on the derived annual frequency (sensitivity knob).",
    )
    severity_cov: float = Field(
        0.7, ge=0.0,
        description="Secondary uncertainty: coefficient of variation of a per-event "
                    "severity multiplier (mean 1, gamma). 0 disables. Fattens the tail "
                    "the way real cat models do (uncertainty in loss given an event).",
    )
    include_lost_revenue: bool = Field(True, description="Value lost energy at LMP.")
    include_repair_cost: bool = Field(True, description="Add direct repair cost.")
    restoration: RestorationModel = Field(default_factory=RestorationModel)
    repair: RepairCostModel = Field(default_factory=RepairCostModel)
    model_version: str = Field(MODEL_VERSION)
