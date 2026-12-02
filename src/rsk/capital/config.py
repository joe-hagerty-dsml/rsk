"""Configuration for the capital engine (economic capital & solvency)."""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_VERSION = "0.1.0"


class CapitalConfig(BaseModel):
    """Economic-capital and solvency parameters over a loss distribution."""

    solvency_confidence: float = Field(
        0.995,
        gt=0.5,
        lt=1.0,
        description="Solvency confidence (0.995 = Solvency-II 1-in-200).",
    )
    ec_confidence: float = Field(
        0.99,
        gt=0.5,
        lt=1.0,
        description="Economic-capital confidence level.",
    )
    cost_of_capital: float = Field(
        0.08,
        gt=0.0,
        description="Annual cost of holding capital (risk margin).",
    )
    stress_return_period: float = Field(
        250.0,
        gt=1.0,
        description="Return period for the headline stress loss.",
    )
    model_version: str = Field(MODEL_VERSION)
