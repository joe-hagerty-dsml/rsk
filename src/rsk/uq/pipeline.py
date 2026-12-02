"""UQ pipeline: convergence CIs + tornado + Sobol sensitivity of the loss model."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rsk.loss.config import LossConfig
from rsk.loss.pipeline import LossPipeline
from rsk.schemas import stamp_envelope
from rsk.uq import kernels
from rsk.uq.config import UQConfig
from rsk.uq.schemas import CONVERGENCE_SCHEMA, SENSITIVITY_SCHEMA, SOBOL_SCHEMA

logger = logging.getLogger(__name__)


@dataclass
class UQResult:
    convergence: pd.DataFrame
    sensitivity: pd.DataFrame  # tornado
    sobol: pd.DataFrame
    values: dict


def _cols(schema) -> list[str]:
    return [f.name for f in schema.fields]


def _metric_of(samples: np.ndarray, metric: str, rp: float) -> float:
    s = np.asarray(samples, dtype=np.float64)
    if s.size == 0:
        return 0.0
    if metric == "AAL":
        return float(s.mean())
    if metric.startswith("VaR_"):
        return float(np.percentile(s, 100.0 * float(metric.split("_")[1])))
    return float(np.percentile(s, 100.0 * (1.0 - 1.0 / rp)))  # PML at RP


class UQPipeline:
    """Uncertainty & global sensitivity of the portfolio loss model."""

    name = "uq"

    def __init__(self, config: UQConfig | None = None) -> None:
        self.config = config or UQConfig()
        self.model_version = self.config.model_version

    def _apply(self, base: LossConfig, overrides: dict) -> LossConfig:
        upd = {"n_sims": self.config.sobol_n_sims}
        for k, v in overrides.items():
            if k == "restoration_median_h":
                upd["restoration"] = base.restoration.model_copy(update={"median_hours": float(v)})
            else:
                upd[k] = float(v)
        return base.model_copy(update=upd)

    def run(
        self,
        impact: pd.DataFrame,
        registry: pd.DataFrame,
        base_config: LossConfig | None = None,
    ) -> UQResult:
        """Convergence CIs + tornado + Sobol for ``metric`` over the loss drivers."""
        cfg = self.config
        base = base_config or LossConfig()
        rng = np.random.default_rng(cfg.seed)
        run_id = uuid.uuid4().hex
        rp = cfg.return_period
        params = list(cfg.param_ranges)
        bounds = np.array([cfg.param_ranges[p] for p in params], dtype=np.float64)

        # a model evaluation = build a loss config, run it, return the metric
        def _eval(pvec: np.ndarray) -> float:
            cfg_i = self._apply(base, dict(zip(params, pvec, strict=False)))
            samples = LossPipeline(cfg_i).run(impact, registry).portfolio_samples
            return _metric_of(samples, cfg.metric, rp)

        def _model(matrix: np.ndarray) -> np.ndarray:
            return np.array([_eval(row) for row in matrix])

        # 1) convergence — base run, AAL std error + bootstrap CI on the metric
        base_samples = LossPipeline(base).run(impact, registry).portfolio_samples
        lo, pt, hi = kernels.bootstrap_ci(
            base_samples,
            lambda s: _metric_of(s, cfg.metric, rp),
            n_boot=cfg.bootstrap_n,
            alpha=cfg.ci_alpha,
            rng=rng,
        )
        aal_lo, aal_pt, aal_hi = kernels.bootstrap_ci(
            base_samples,
            lambda s: float(s.mean()),
            n_boot=cfg.bootstrap_n,
            alpha=cfg.ci_alpha,
            rng=rng,
        )
        convergence = pd.DataFrame(
            [
                {
                    "metric": cfg.metric,
                    "point_usd": pt,
                    "ci_low_usd": lo,
                    "ci_high_usd": hi,
                    "std_error_usd": None,
                },
                {
                    "metric": "AAL",
                    "point_usd": aal_pt,
                    "ci_low_usd": aal_lo,
                    "ci_high_usd": aal_hi,
                    "std_error_usd": kernels.mc_standard_error(base_samples),
                },
            ]
        )
        convergence = stamp_envelope(
            convergence, source="uq", model_version=self.model_version, config=cfg, run_id=run_id
        )[_cols(CONVERGENCE_SCHEMA)]

        # 2) tornado — perturb each driver ± around its base/mid value
        mid = {p: 0.5 * (b[0] + b[1]) for p, b in zip(params, bounds, strict=False)}
        rows = []
        for p in params:
            lo_v = {**mid, p: mid[p] * (1 - cfg.tornado_perturbation)}
            hi_v = {**mid, p: mid[p] * (1 + cfg.tornado_perturbation)}
            m_lo = _eval(np.array([lo_v[q] for q in params]))
            m_hi = _eval(np.array([hi_v[q] for q in params]))
            swing = abs(m_hi - m_lo)
            rows.append(
                {
                    "parameter": p,
                    "low_metric_usd": m_lo,
                    "high_metric_usd": m_hi,
                    "swing_usd": swing,
                    "swing_pct": (swing / pt * 100.0) if pt else 0.0,
                }
            )
        sensitivity = pd.DataFrame(rows).sort_values("swing_usd", ascending=False)
        sensitivity = stamp_envelope(
            sensitivity, source="uq", model_version=self.model_version, config=cfg, run_id=run_id
        )[_cols(SENSITIVITY_SCHEMA)]

        # 3) Sobol — variance-based global sensitivity
        si, sti = kernels.sobol_indices(_model, bounds, n_base=cfg.sobol_n_base, rng=rng)
        sobol = pd.DataFrame({"parameter": params, "first_order": si, "total_order": sti})
        sobol = stamp_envelope(
            sobol, source="uq", model_version=self.model_version, config=cfg, run_id=run_id
        )[_cols(SOBOL_SCHEMA)]

        values = {
            "metric": cfg.metric,
            "point": pt,
            "ci_low": lo,
            "ci_high": hi,
            "top_driver": sensitivity.iloc[0]["parameter"] if len(sensitivity) else None,
        }
        logger.info(
            "uq: %s $%.0f (%.0f–%.0f CI), top driver=%s",
            cfg.metric,
            pt,
            lo,
            hi,
            values["top_driver"],
        )
        return UQResult(convergence=convergence, sensitivity=sensitivity, sobol=sobol, values=values)
