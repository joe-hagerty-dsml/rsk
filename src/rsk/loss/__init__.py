"""Loss engine — frequency × severity → annual-loss distributions.

Turns per-asset hazard impact into a catastrophe-style loss model: annual event
frequency from outage probability, per-event severity (lost energy revenue +
repair cost), and a compound-Poisson Monte Carlo aggregating to per-asset and
portfolio annual-loss distributions. Feeds :mod:`rsk.metrics` (EP curves, PML,
VaR/TVaR) and :mod:`rsk.capital`.

Importing this package registers the ``loss.*`` schemas.
"""

from __future__ import annotations

from rsk.loss import contracts  # noqa: F401  (registers schemas)
from rsk.loss.config import LossConfig
from rsk.loss.pipeline import LossPipeline, LossResult

__all__ = ["LossConfig", "LossPipeline", "LossResult"]
