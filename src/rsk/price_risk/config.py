"""Configuration for the price-risk engine (LMP scenarios → revenue-at-risk)."""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_VERSION = "0.1.0"


class PriceRiskConfig(BaseModel):
    """Market-price scenario parameters for generation revenue-at-risk."""

    lmp_mean_usd_mwh: float = Field(40.0, gt=0.0, description="Mean annual LMP.")
    lmp_log_sigma: float = Field(
        0.4,
        gt=0.0,
        description="Lognormal volatility of the annual LMP.",
    )
    capacity_factor: float = Field(
        0.45,
        gt=0.0,
        le=1.0,
        description="Average generation capacity factor.",
    )
    hours_per_year: float = Field(8760.0, gt=0.0)
    n_sims: int = Field(10_000, ge=100)
    downside_alpha: float = Field(
        0.05,
        gt=0.0,
        lt=0.5,
        description="Downside quantile for revenue-at-risk.",
    )
    seed: int = Field(20260724)
    model_version: str = Field(MODEL_VERSION)
