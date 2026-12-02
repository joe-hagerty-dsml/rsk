"""Capital pipeline: annual-loss distribution → economic capital & solvency."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rsk.capital import kernels
from rsk.capital.config import CapitalConfig
from rsk.capital.schemas import SUMMARY_SCHEMA
from rsk.schemas import stamp_envelope

logger = logging.getLogger(__name__)


@dataclass
class CapitalResult:
    summary: pd.DataFrame
    values: dict


def _cols(schema) -> list[str]:
    return [f.name for f in schema.fields]


class CapitalPipeline:
    """Economic capital, reserve, risk margin, and solvency stress from losses."""

    name = "capital"

    def __init__(self, config: CapitalConfig | None = None) -> None:
        self.config = config or CapitalConfig()
        self.model_version = self.config.model_version

    def run(self, portfolio_samples: np.ndarray) -> CapitalResult:
        """Compute capital metrics from a 1-D array of simulated annual losses."""
        cfg = self.config
        s = np.asarray(portfolio_samples, dtype=np.float64)
        run_id = uuid.uuid4().hex

        aal = float(s.mean()) if s.size else 0.0
        ec_tvar = kernels.economic_capital(s, cfg.ec_confidence, method="tvar")
        ec_var = kernels.economic_capital(s, cfg.ec_confidence, method="var")
        solvency_capital = kernels.economic_capital(
            s,
            cfg.solvency_confidence,
            method="var",
        )  # SCR-style: 1-in-200 VaR net of expected
        values = {
            "reserve_aal": aal,
            "economic_capital_var": ec_var,
            "economic_capital_tvar": ec_tvar,
            "solvency_capital_requirement": solvency_capital,
            "risk_margin": kernels.capital_charge(ec_tvar, cfg.cost_of_capital),
            f"stress_loss_rp{int(cfg.stress_return_period)}": kernels.return_period_loss(
                s, cfg.stress_return_period
            ),
            "total_capital_need": aal + solvency_capital,
        }

        summary = pd.DataFrame({"metric": list(values), "value_usd": list(values.values())})
        summary = stamp_envelope(
            summary,
            source="capital",
            model_version=self.model_version,
            config=cfg,
            run_id=run_id,
        )[_cols(SUMMARY_SCHEMA)]

        logger.info(
            "capital: reserve $%.0f, SCR $%.0f, risk margin $%.0f",
            aal,
            solvency_capital,
            values["risk_margin"],
        )
        return CapitalResult(summary=summary, values=values)
