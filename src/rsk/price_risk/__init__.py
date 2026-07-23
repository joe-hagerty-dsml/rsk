"""Price-risk engine — generation revenue-at-risk from LMP volatility.

Independent of the hazard chain: simulates annual-average LMP scenarios and, for
each generation asset, the resulting energy-revenue distribution and its
revenue-at-risk (the downside shortfall below expected revenue in a bad price year).

Importing this package registers the ``price_risk.*`` schemas.
"""

from __future__ import annotations

from rsk.price_risk import contracts  # noqa: F401  (registers schemas)
from rsk.price_risk.config import PriceRiskConfig
from rsk.price_risk.pipeline import PriceRiskPipeline

__all__ = ["PriceRiskConfig", "PriceRiskPipeline"]
