"""Market / economic-exposure configuration (L4d).

Turns per-asset impact (outage probability, derate) into dollar-risk and a
reliability-exposure score by valuing the energy at risk at a locational
marginal price (LMP). Knobs load from ``configs/market/*.yaml`` or default here.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

MODEL_VERSION = "0.1.0"


class ReliabilityWeights(BaseModel):
    """Blend weights for the reliability-exposure score (outage + derate)."""

    outage: float = Field(0.7, ge=0.0, le=1.0)
    derate: float = Field(0.3, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> ReliabilityWeights:
        if abs((self.outage + self.derate) - 1.0) > 1e-6:
            raise ValueError("reliability weights must sum to 1.0")
        return self


class MarketSourceFlags(BaseModel):
    """Toggle market data sources. GridStatus needs the ``market`` extra."""

    gridstatus: bool = Field(False, description="Fetch ISO LMPs via gridstatus.")
    eia930: bool = Field(False, description="EIA-930 balancing-authority demand.")


class MarketConfig(BaseModel):
    """Root config for the economic-exposure pipeline."""

    default_lmp_usd_mwh: float = Field(
        40.0,
        gt=0.0,
        description="Flat LMP used when no market series is supplied (offline default).",
    )
    hours_at_risk_per_day: float = Field(
        24.0,
        gt=0.0,
        le=24.0,
        description="Exposure window per day used to convert MW to MWh.",
    )
    iso: str | None = Field(
        None,
        description="ISO/RTO code for GridStatus LMPs (e.g. ISONE, PJM, CAISO).",
    )
    reliability_weights: ReliabilityWeights = Field(default_factory=ReliabilityWeights)
    sources: MarketSourceFlags = Field(default_factory=MarketSourceFlags)
    model_version: str = Field(MODEL_VERSION)
