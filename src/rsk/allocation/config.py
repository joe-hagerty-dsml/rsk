"""Configuration for the allocation / rate-making engine."""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_VERSION = "0.1.0"


class AllocationConfig(BaseModel):
    """Capital-allocation + technical-rate parameters."""

    capital_alpha: float = Field(
        0.99,
        gt=0.5,
        lt=1.0,
        description="Confidence for the TVaR capital measure the risk load prices.",
    )
    cost_of_capital: float = Field(
        0.08,
        gt=0.0,
        description="Annual cost of the allocated capital (RORAC hurdle).",
    )
    expense_loading: float = Field(
        0.15,
        ge=0.0,
        description="Multiplicative loading for expenses/profit.",
    )
    var_band: float = Field(
        0.01,
        gt=0.0,
        lt=0.2,
        description="Quantile half-width for the co-VaR band estimate.",
    )
    default_exposure_mw: float = Field(
        30.0,
        gt=0.0,
        description="Exposure base for assets lacking capacity.",
    )
    model_version: str = Field(MODEL_VERSION)
