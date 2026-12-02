"""Configuration for the UQ / sensitivity engine."""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_VERSION = "0.1.0"

#: Loss-model drivers exposed to sensitivity/Sobol, with (low, high) ranges.
DEFAULT_PARAM_RANGES: dict[str, tuple[float, float]] = {
    "frequency_scale": (0.5, 1.5),
    "severity_cov": (0.3, 1.2),
    "lmp_usd_mwh": (20.0, 80.0),
    "restoration_median_h": (12.0, 72.0),
}


class UQConfig(BaseModel):
    """Uncertainty-quantification + global-sensitivity settings."""

    metric: str = Field(
        "PML_250",
        description="Target metric for sensitivity (PML_250 / AAL / VaR_0.99).",
    )
    return_period: float = Field(250.0, gt=1.0, description="RP for a PML_* metric.")
    bootstrap_n: int = Field(500, ge=50, description="Bootstrap resamples for CIs.")
    ci_alpha: float = Field(0.10, gt=0.0, lt=1.0, description="CI level (0.10 = 90%).")
    tornado_perturbation: float = Field(
        0.25,
        gt=0.0,
        description="±fraction to perturb each driver in the tornado.",
    )
    sobol_n_base: int = Field(
        64,
        ge=8,
        description="Saltelli base samples (total runs = n_base·(d+2)).",
    )
    sobol_n_sims: int = Field(
        3000,
        ge=500,
        description="Loss sims per Sobol/tornado evaluation (kept small).",
    )
    param_ranges: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: dict(DEFAULT_PARAM_RANGES),
    )
    seed: int = Field(20260728)
    model_version: str = Field(MODEL_VERSION)
