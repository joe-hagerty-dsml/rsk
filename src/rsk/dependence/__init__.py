"""Dependence engine — copula correlation of per-asset losses.

The loss engine treats assets independently; real concurrent/compound hazards
correlate them, which fattens the portfolio tail. This module applies a Gaussian
copula (spatial or flat correlation) to the per-asset loss samples — preserving
each marginal — and quantifies the tail uplift (PML/TVaR) vs the independent case.

Importing this package registers the ``dependence.*`` schemas.
"""

from __future__ import annotations

from rsk.dependence import contracts  # noqa: F401  (registers schemas)
from rsk.dependence.config import DependenceConfig
from rsk.dependence.pipeline import DependencePipeline, DependenceResult

__all__ = ["DependenceConfig", "DependencePipeline", "DependenceResult"]
