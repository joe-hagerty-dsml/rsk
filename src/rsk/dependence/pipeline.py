"""Dependence pipeline: correlate per-asset losses → fatter portfolio tail."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rsk.dependence import kernels
from rsk.dependence.config import DependenceConfig
from rsk.dependence.schemas import CORRELATED_LOSS_SCHEMA, TAIL_COMPARISON_SCHEMA
from rsk.schemas import stamp_envelope

logger = logging.getLogger(__name__)


@dataclass
class DependenceResult:
    """Correlated portfolio samples + independent-vs-correlated tail comparison."""

    portfolio_samples: np.ndarray
    correlated_portfolio_loss: pd.DataFrame
    tail_comparison: pd.DataFrame
    asset_samples: np.ndarray = None  # correlated per-asset matrix (for allocation)


def _cols(schema) -> list[str]:
    return [f.name for f in schema.fields]


def _pml(s, rp):
    return float(np.percentile(s, 100.0 * (1.0 - 1.0 / rp))) if s.size else 0.0


def _tvar(s, a):
    if s.size == 0:
        return 0.0
    var = np.percentile(s, 100.0 * a)
    tail = s[s >= var]
    return float(tail.mean()) if tail.size else float(var)


class DependencePipeline:
    """Apply a Gaussian copula to per-asset loss samples and quantify the uplift."""

    name = "dependence"

    def __init__(self, config: DependenceConfig | None = None) -> None:
        self.config = config or DependenceConfig()
        self.model_version = self.config.model_version

    def run(self, loss_result, registry: pd.DataFrame) -> DependenceResult:
        """Correlate ``loss_result.asset_samples`` and compare tails.

        Args:
            loss_result: a ``rsk.loss.LossResult`` (needs ``asset_samples`` +
                ``asset_ids``).
            registry: ``asset_registry`` (for ``centroid_lat``/``centroid_lon``).
        """
        cfg = self.config
        samples = np.asarray(loss_result.asset_samples, dtype=np.float64)
        asset_ids = list(loss_result.asset_ids)
        if samples.size == 0 or samples.shape[1] == 0:
            return self._empty()

        n_assets = samples.shape[1]
        corr = self._correlation(asset_ids, registry, n_assets)
        rng = np.random.default_rng(cfg.seed)
        if cfg.copula == "t":
            correlated = kernels.t_copula_reorder(samples, corr, rng, cfg.t_df, jitter=cfg.jitter)
        else:
            correlated = kernels.gaussian_copula_reorder(samples, corr, rng, jitter=cfg.jitter)

        indep_port = samples.sum(axis=1)
        corr_port = correlated.sum(axis=1)
        run_id = uuid.uuid4().hex

        n_sims = corr_port.shape[0]
        cpl = pd.DataFrame(
            {
                "sim_id": np.arange(n_sims, dtype=np.int64),
                "annual_loss_usd": corr_port,
            }
        )
        cpl = stamp_envelope(
            cpl, source="dependence", model_version=self.model_version, config=cfg, run_id=run_id
        )[_cols(CORRELATED_LOSS_SCHEMA)]

        rows = []
        for name, i_val, c_val in [
            ("AAL", indep_port.mean(), corr_port.mean()),
            ("PML_250", _pml(indep_port, 250), _pml(corr_port, 250)),
            ("VaR_0.99", np.percentile(indep_port, 99), np.percentile(corr_port, 99)),
            ("TVaR_0.99", _tvar(indep_port, 0.99), _tvar(corr_port, 0.99)),
        ]:
            rows.append(
                {
                    "metric": name,
                    "independent_usd": float(i_val),
                    "correlated_usd": float(c_val),
                    "uplift_ratio": float(c_val / i_val) if i_val else 1.0,
                }
            )
        comparison = stamp_envelope(
            pd.DataFrame(rows),
            source="dependence",
            model_version=self.model_version,
            config=cfg,
            run_id=run_id,
        )[_cols(TAIL_COMPARISON_SCHEMA)]

        logger.info(
            "dependence: PML250 uplift ×%.2f (indep $%.0f → corr $%.0f)",
            _pml(corr_port, 250) / max(_pml(indep_port, 250), 1.0),
            _pml(indep_port, 250),
            _pml(corr_port, 250),
        )
        return DependenceResult(corr_port, cpl, comparison, asset_samples=correlated)

    def _correlation(self, asset_ids, registry, n_assets):
        cfg = self.config
        if cfg.use_spatial and {"centroid_lat", "centroid_lon"}.issubset(registry.columns):
            reg = registry.set_index("asset_id").reindex(asset_ids)
            lat = pd.to_numeric(reg["centroid_lat"], errors="coerce").to_numpy()
            lon = pd.to_numeric(reg["centroid_lon"], errors="coerce").to_numpy()
            if not np.isnan(lat).any():
                return kernels.spatial_correlation(lat, lon, cfg.correlation_length_km)
        return kernels.flat_correlation(n_assets, cfg.base_rho)

    def _empty(self) -> DependenceResult:
        return DependenceResult(
            np.zeros(0),
            pd.DataFrame(columns=_cols(CORRELATED_LOSS_SCHEMA)),
            pd.DataFrame(columns=_cols(TAIL_COMPARISON_SCHEMA)),
        )
