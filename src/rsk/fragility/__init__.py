"""Fragility / vulnerability layer (L4b).

Translates per-asset inherited hazard indices into asset-level impact —
outage probability, capacity derate, flow reduction — via a resolvable curve
library. A complete "which assets are at risk and how much" product that needs
no network simulator.

Importing this package registers the ``impact.*`` schemas (side effect of
importing :mod:`.contracts`).
"""

from __future__ import annotations

from rsk.fragility import contracts  # noqa: F401  (registers schemas)
from rsk.fragility.config import (
    FragilityConfig,
    FragilityCurve,
    ImpactFunctions,
    PiecewiseCurve,
)
from rsk.fragility.pipeline import FragilityPipeline

__all__ = [
    "FragilityConfig",
    "FragilityCurve",
    "FragilityPipeline",
    "ImpactFunctions",
    "PiecewiseCurve",
]
