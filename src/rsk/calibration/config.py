"""Configuration for the calibration harness."""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_VERSION = "0.1.0"


class CalibrationConfig(BaseModel):
    """Which loss-model parameters to fit to observed experience, and how."""

    fit_frequency: bool = Field(True, description="Fit the annual event frequency scale.")
    fit_duration: bool = Field(
        True,
        description="Fit the lognormal restoration duration (median, beta).",
    )
    fit_severity_cov: bool = Field(
        True,
        description="Fit secondary uncertainty (CoV of per-event loss).",
    )
    min_events: int = Field(
        5,
        ge=1,
        description="Minimum observed events required to fit a parameter.",
    )
    model_version: str = Field(MODEL_VERSION)
