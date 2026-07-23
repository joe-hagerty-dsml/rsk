"""Configuration for the metrics engine (EP curve + tail metrics)."""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_VERSION = "0.1.0"


class MetricsConfig(BaseModel):
    """Return periods and confidence levels for the risk metrics."""

    return_periods: list[float] = Field(
        default_factory=lambda: [2, 5, 10, 25, 50, 100, 250, 500],
        description="Return periods (years) for the EP curve + PML.",
    )
    var_alphas: list[float] = Field(
        default_factory=lambda: [0.95, 0.99, 0.995],
        description="Confidence levels for VaR / TVaR.",
    )
    pml_return_period: float = Field(250.0, gt=1.0, description="Headline PML RP.")
    ep_curve_points: int = Field(200, ge=10, description="Points in the EP curve.")
    model_version: str = Field(MODEL_VERSION)
