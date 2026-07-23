"""Capital engine — economic capital, reserving, and solvency from losses.

Turns the portfolio annual-loss distribution into: a reserve (expected loss),
economic capital (unexpected loss = risk measure − AAL), a risk margin (cost of
holding that capital), and a Solvency-II-style 1-in-200 capital requirement.

Importing this package registers the ``capital.*`` schemas.
"""

from __future__ import annotations

from rsk.capital import contracts  # noqa: F401  (registers schemas)
from rsk.capital.config import CapitalConfig
from rsk.capital.pipeline import CapitalPipeline, CapitalResult

__all__ = ["CapitalConfig", "CapitalPipeline", "CapitalResult"]
