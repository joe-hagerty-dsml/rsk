"""Configuration for the dependence engine (copula correlation of losses)."""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_VERSION = "0.1.0"


class DependenceConfig(BaseModel):
    """How to correlate per-asset annual losses into a portfolio tail.

    A Gaussian copula reorders each asset's (marginal-preserving) loss samples so
    that bad years co-occur — spatially close assets are more correlated (shared
    weather), which fattens the portfolio tail vs the independent assumption.
    """

    use_spatial: bool = Field(
        True,
        description="Build correlation from asset proximity (else flat rho).",
    )
    correlation_length_km: float = Field(
        150.0,
        gt=0.0,
        description="e-folding distance for spatial correlation.",
    )
    base_rho: float = Field(
        0.25,
        ge=0.0,
        le=0.99,
        description="Flat correlation when spatial is off / coords missing.",
    )
    copula: str = Field(
        "t",
        pattern="^(gaussian|t)$",
        description="Copula family. 't' adds tail dependence (extreme co-movement); "
        "'gaussian' has none. t is the bleeding-edge default.",
    )
    t_df: float = Field(
        5.0,
        gt=2.0,
        description="Student-t degrees of freedom (lower → heavier joint tails).",
    )
    jitter: float = Field(
        1e-8,
        ge=0.0,
        description="Diagonal jitter for Cholesky stability.",
    )
    seed: int = Field(20260723)
    model_version: str = Field(MODEL_VERSION)
