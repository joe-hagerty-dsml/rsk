"""Market / economic-exposure layer (L4d).

Values per-asset impact at locational marginal prices to produce dollar-risk
and a reliability-exposure score. Depends only on the Phase-2 impact output, so
it ships independently of any network simulator.

Importing this package registers the ``market.*`` schemas.
"""

from __future__ import annotations

from rsk.market import contracts  # noqa: F401  (registers schemas)
from rsk.market.config import MarketConfig
from rsk.market.lmp import (
    ConstantLMPProvider,
    FrameLMPProvider,
    LMPProvider,
)
from rsk.market.pipeline import MarketExposurePipeline

__all__ = [
    "ConstantLMPProvider",
    "FrameLMPProvider",
    "LMPProvider",
    "MarketConfig",
    "MarketExposurePipeline",
]
