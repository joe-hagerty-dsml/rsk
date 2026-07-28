"""Allocation / rate-making engine — turn the loss distribution into prices.

Uses two families of partial derivatives:

- **Euler capital allocation** — the co-TVaR marginal contribution ``∂TVaRα/∂xᵢ``
  per asset (coherent: sums to the portfolio TVaR), the risk-load basis for rates.
- **Analytical ∂AAL** — closed-form partials of expected annual loss wrt frequency,
  capacity, and LMP.

Produces per-asset **technical rates** = pure premium (AAL/exposure) + cost-of-
capital risk load + expense loading (``allocation.asset_rate``).

Importing this package registers the ``allocation.*`` schemas.
"""

from __future__ import annotations

from rsk.allocation import contracts  # noqa: F401  (registers schemas)
from rsk.allocation.config import AllocationConfig
from rsk.allocation.pipeline import AllocationPipeline, AllocationResult

__all__ = ["AllocationConfig", "AllocationPipeline", "AllocationResult"]
