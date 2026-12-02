"""Metrics pipeline: annual-loss samples → EP curve + tail-risk summary."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rsk.metrics import kernels
from rsk.metrics.config import MetricsConfig
from rsk.metrics.schemas import EP_CURVE_SCHEMA, SUMMARY_SCHEMA
from rsk.schemas import stamp_envelope

logger = logging.getLogger(__name__)


@dataclass
class MetricsResult:
    """EP curve + a tidy summary of headline risk metrics."""

    ep_curve: pd.DataFrame
    summary: pd.DataFrame
    values: dict  # metric name -> value (for programmatic use)


def _cols(schema) -> list[str]:
    return [f.name for f in schema.fields]


class MetricsPipeline:
    """Compute AAL, EP curve, PML, VaR/TVaR from a loss-sample distribution."""

    name = "metrics"

    def __init__(self, config: MetricsConfig | None = None) -> None:
        self.config = config or MetricsConfig()
        self.model_version = self.config.model_version

    def run(self, portfolio_samples: np.ndarray) -> MetricsResult:
        """Compute risk metrics from a 1-D array of simulated annual losses."""
        cfg = self.config
        samples = np.asarray(portfolio_samples, dtype=np.float64)
        run_id = uuid.uuid4().hex

        rps = np.array(cfg.return_periods, dtype=np.float64)
        rp_losses = kernels.return_period_loss(samples, rps)
        losses, eps = kernels.exceedance_curve(samples, n_points=cfg.ep_curve_points)

        ep_curve = pd.DataFrame(
            {
                "loss_usd": losses,
                "exceedance_prob": eps,
                "return_period": np.where(eps > 0, 1.0 / eps, np.nan),
            }
        )
        ep_curve = stamp_envelope(
            ep_curve,
            source="metrics",
            model_version=self.model_version,
            config=cfg,
            run_id=run_id,
        )[_cols(EP_CURVE_SCHEMA)]

        # headline summary
        values: dict[str, float] = {"AAL": kernels.aal(samples)}
        for rp, loss in zip(cfg.return_periods, rp_losses, strict=False):
            values[f"RP{int(rp)}_loss"] = float(loss)
        values[f"PML_{int(cfg.pml_return_period)}"] = kernels.pml(
            samples,
            cfg.pml_return_period,
        )
        for a in cfg.var_alphas:
            values[f"VaR_{a:g}"] = kernels.value_at_risk(samples, a)
            values[f"TVaR_{a:g}"] = kernels.tail_value_at_risk(samples, a)
        values["std"] = float(samples.std()) if samples.size else 0.0
        values["max"] = float(samples.max()) if samples.size else 0.0

        summary = pd.DataFrame({"metric": list(values), "value_usd": list(values.values())})
        summary = stamp_envelope(
            summary,
            source="metrics",
            model_version=self.model_version,
            config=cfg,
            run_id=run_id,
        )[_cols(SUMMARY_SCHEMA)]

        logger.info(
            "metrics: AAL $%.0f, PML%d $%.0f, TVaR99 $%.0f",
            values["AAL"],
            int(cfg.pml_return_period),
            values[f"PML_{int(cfg.pml_return_period)}"],
            values.get("TVaR_0.99", 0.0),
        )
        return MetricsResult(ep_curve=ep_curve, summary=summary, values=values)
