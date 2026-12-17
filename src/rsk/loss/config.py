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


class MixingModel(BaseModel):
    """Year-to-year variation in the frequency itself: a common shock.

    A plain compound-Poisson model gives every simulated year the same
    expected frequency and lets only the Poisson draw vary. That is a
    strong assumption and usually a wrong one: a bad winter raises the
    rate for *every* asset at once, which is where dependence between
    assets - and between perils - actually comes from.

    This mixes the rate with a mean-one random factor shared by all
    assets and all perils in a run, so

        N_a | G ~ Poisson(lambda_a * G),   E[G] = 1,   CV[G] = cv

    which is a negative binomial marginally, with

        E[N] = lambda,   Var[N] = lambda + cv^2 * lambda^2.

    The mean is therefore untouched and only the spread and the
    dependence move, which is what makes ``cv`` safe to turn up: it
    cannot quietly change the expected loss.

    ``cv = 0`` disables it and reproduces the independent-Poisson model
    exactly. That is the default, because turning it on changes every
    tail number a caller has already published, and a library should not
    make that decision for them. It is still the wrong model for a
    weather-driven portfolio, and a study that leaves it at zero is
    assuming that no two assets ever have a bad year together.
    """

    cv: float = Field(
        0.0,
        ge=0.0,
        le=5.0,
        description="Coefficient of variation of the shared frequency "
        "multiplier. 0 disables mixing. 0.2-0.5 is a typical range for a "
        "weather-driven book.",
    )


class RepairCostModel(BaseModel):
    """Direct repair/crew cost per event: a fixed component + a per-MW component.

    Defaults are modest (crew/dispatch scale) so severity is dominated by lost
    energy revenue. Raise ``per_mw_usd`` toward replacement scale for hazards
    that physically destroy equipment (e.g. severe ice/wind on lines).
    """

    fixed_usd: float = Field(5_000.0, ge=0.0, description="Fixed $ per event.")
    per_mw_usd: float = Field(0.0, ge=0.0, description="$ per MW of asset capacity.")


class HazardSeverity(BaseModel):
    """Per-hazard severity overrides.

    Different perils damage the same asset in very different ways: a wind
    gust trips a line for hours, a flood submerges a substation for weeks
    and ruins the transformer. A single global restoration/repair pair
    cannot express that, so each hazard may override either or both.
    Unset fields fall back to the global :class:`LossConfig` values.
    """

    restoration: RestorationModel | None = None
    repair: RepairCostModel | None = None


def _default_hazard_severity() -> dict[str, HazardSeverity]:
    """Seed severity library keyed by hzrd hazard key.

    Durations and repair scales are order-of-magnitude engineering
    judgement, NOT calibrated to loss experience — see the model notes.
    """
    return {
        # Inundation: long dewater/clean/re-commission cycle, and submerged
        # switchgear and transformers are frequently replaced, not repaired.
        "flood": HazardSeverity(
            restoration=RestorationModel(median_hours=120.0, beta=0.8, max_hours=2160.0),
            repair=RepairCostModel(fixed_usd=75_000.0, per_mw_usd=12_000.0),
        ),
    }


class LossConfig(BaseModel):
    """Root config for the loss Monte Carlo."""

    n_sims: int = Field(10_000, ge=100, description="Simulated years.")
    seed: int = Field(20260707, description="RNG seed for reproducibility.")
    lmp_usd_mwh: float = Field(
        40.0,
        gt=0.0,
        description="Fallback energy price for lost-revenue severity.",
    )
    default_capacity_mw: float = Field(
        30.0,
        gt=0.0,
        description="Capacity for assets lacking one (lines/substations).",
    )
    frequency_cap_per_year: float = Field(
        52.0,
        gt=0.0,
        description="Cap on an asset's annual event frequency.",
    )
    frequency_scale: float = Field(
        1.0,
        ge=0.0,
        description="Multiplier on the derived annual frequency (sensitivity knob).",
    )
    severity_cov: float = Field(
        0.7,
        ge=0.0,
        description="Secondary uncertainty: coefficient of variation of a per-event "
        "severity multiplier (mean 1, gamma). 0 disables. Fattens the tail "
        "the way real cat models do (uncertainty in loss given an event).",
    )
    include_lost_revenue: bool = Field(True, description="Value lost energy at LMP.")
    include_repair_cost: bool = Field(True, description="Add direct repair cost.")
    mixing: MixingModel = Field(
        default_factory=MixingModel,
        description="Shared year-to-year frequency shock; off by default.",
    )
    restoration: RestorationModel = Field(default_factory=RestorationModel)
    repair: RepairCostModel = Field(default_factory=RepairCostModel)
    hazard_overrides: dict[str, HazardSeverity] = Field(
        default_factory=_default_hazard_severity,
        description="Per-hazard restoration/repair overrides, keyed by hzrd "
        "hazard key. Hazards absent here use the global values.",
    )
    model_version: str = Field(MODEL_VERSION)

    def severity_for(self, hazard: str | None) -> tuple[RestorationModel, RepairCostModel]:
        """Resolve ``(restoration, repair)`` for one hazard, with fallback."""
        override = self.hazard_overrides.get(hazard) if hazard else None
        if override is None:
            return self.restoration, self.repair
        return (
            override.restoration or self.restoration,
            override.repair or self.repair,
        )
