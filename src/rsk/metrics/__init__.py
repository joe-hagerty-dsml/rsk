"""Actuarial risk metrics — EP curves, AAL/PML, VaR/TVaR over a loss distribution.

Consumes the annual-loss samples from :mod:`rsk.loss` and produces the standard
catastrophe/enterprise-risk metrics: Average Annual Loss, the exceedance-
probability curve, Probable Maximum Loss at return periods, and Value-/Tail-
Value-at-Risk.

Importing this package registers the ``metrics.*`` schemas.
"""

from __future__ import annotations

from rsk.metrics import contracts  # noqa: F401  (registers schemas)
from rsk.metrics.config import MetricsConfig
from rsk.metrics.pipeline import MetricsPipeline, MetricsResult

__all__ = ["MetricsConfig", "MetricsPipeline", "MetricsResult"]
