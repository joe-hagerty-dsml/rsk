"""Reliability engine — unserved-energy cost from network consequence.

Values the load-/throughput-not-served produced by the network sim adapters at
the Value of Lost Load (VOLL), giving a daily and total reliability cost.

Importing this package registers the ``reliability.*`` schemas.
"""

from __future__ import annotations

from rsk.reliability import contracts  # noqa: F401  (registers schemas)
from rsk.reliability.config import ReliabilityConfig
from rsk.reliability.pipeline import ReliabilityPipeline, ReliabilityResult

__all__ = ["ReliabilityConfig", "ReliabilityPipeline", "ReliabilityResult"]
