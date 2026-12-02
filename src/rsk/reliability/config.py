"""Configuration for the reliability engine (outage cost via VOLL)."""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_VERSION = "0.1.0"


class ReliabilityConfig(BaseModel):
    """Value-of-lost-load and duration for costing unserved energy."""

    voll_usd_mwh: float = Field(
        9_000.0,
        gt=0.0,
        description="Value of Lost Load ($/MWh) applied to unserved energy.",
    )
    hours_per_day: float = Field(
        24.0,
        gt=0.0,
        le=24.0,
        description="Hours a daily load-not-served figure is sustained.",
    )
    model_version: str = Field(MODEL_VERSION)
