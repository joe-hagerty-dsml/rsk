"""Uncertainty quantification & global sensitivity for the actuarial loss model.

The engines elsewhere report point estimates; this closes the gap with hzrd's
sensitivity apparatus by quantifying *how confident* and *what drives* them:

- **convergence** — Monte-Carlo standard error on AAL + bootstrap confidence
  intervals on the headline metric (AAL / PML / VaR).
- **sensitivity** — a tornado of one-at-a-time driver perturbations.
- **sobol** — variance-based first-order and total-order global sensitivity
  indices (Saltelli) attributing metric variance to each loss driver.

Importing this package registers the ``uq.*`` schemas.
"""

from __future__ import annotations

from rsk.uq import contracts  # noqa: F401  (registers schemas)
from rsk.uq.config import UQConfig
from rsk.uq.pipeline import UQPipeline, UQResult

__all__ = ["UQConfig", "UQPipeline", "UQResult"]
