"""Loss pipeline: impact → compound-Poisson annual-loss distribution.

Consumes ``impact.asset_impact`` (per asset per day: outage probability) and the
asset registry (capacity), optionally the market exposure (for per-asset LMP),
and produces per-asset and portfolio annual-loss distributions via Monte Carlo.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from rsk.loss import kernels
from rsk.loss.config import LossConfig
from rsk.loss.schemas import ASSET_LOSS_SCHEMA, PORTFOLIO_LOSS_SCHEMA
from rsk.schemas import stamp_envelope

logger = logging.getLogger(__name__)


@dataclass
class LossResult:
    """Loss engine output: summary tables + the raw Monte-Carlo samples."""

    asset_loss: pd.DataFrame  # loss.asset_loss
    portfolio_loss: pd.DataFrame  # loss.portfolio_loss (per sim)
    portfolio_samples: np.ndarray  # (n_sims,) annual portfolio loss
    asset_samples: np.ndarray = field(repr=False, default=None)  # (n_sims, n_assets)
    asset_ids: list = field(default_factory=list)


def _asset_cols(schema) -> list[str]:
    return [f.name for f in schema.fields]


class LossPipeline:
    """Frequency × severity → per-asset and portfolio annual-loss distributions."""

    name = "loss"

    def __init__(self, config: LossConfig | None = None) -> None:
        self.config = config or LossConfig()
        self.model_version = self.config.model_version

    def run(
        self,
        impact: pd.DataFrame,
        registry: pd.DataFrame,
        market: pd.DataFrame | None = None,
    ) -> LossResult:
        """Simulate annual losses from asset impact.

        Args:
            impact: ``impact.asset_impact`` (needs ``asset_id``, ``outage_probability``).
            registry: ``asset_registry`` (provides ``capacity_mw``, ``asset_type``).
            market: optional ``market.economic_exposure`` for per-asset mean LMP.
        """
        cfg = self.config
        if impact.empty:
            return self._empty()

        # Perils are simulated separately: an asset exposed to both wind and
        # flood accumulates BOTH event streams, and each carries its own
        # restoration duration and repair cost. Averaging the outage
        # probability across hazards (the single-peril shortcut) would both
        # understate frequency and force one severity on every peril.
        hazards = [h for h in impact["hazard"].dropna().unique()] if "hazard" in impact.columns else [None]
        freq_by_asset = impact.groupby("asset_id")["outage_probability"].mean()
        asset_ids = list(freq_by_asset.index)

        reg = registry.set_index("asset_id")
        capacity = (
            pd.to_numeric(
                reg.reindex(asset_ids).get("capacity_mw"),
                errors="coerce",
            )
            .fillna(cfg.default_capacity_mw)
            .to_numpy(dtype=np.float64)
        )
        asset_type = reg.reindex(asset_ids).get("asset_type")
        asset_type = asset_type.to_numpy() if asset_type is not None else np.array([None] * len(asset_ids))

        # per-asset LMP (market mean) or flat default
        if market is not None and not market.empty and "lmp_usd_mwh" in market:
            lmp_series = market.groupby("asset_id")["lmp_usd_mwh"].mean()
            lmp = lmp_series.reindex(asset_ids).fillna(cfg.lmp_usd_mwh).to_numpy(dtype=np.float64)
        else:
            lmp = np.full(len(asset_ids), cfg.lmp_usd_mwh, dtype=np.float64)

        rng = np.random.default_rng(cfg.seed)
        index_of = {aid: i for i, aid in enumerate(asset_ids)}
        matrix = np.zeros((cfg.n_sims, len(asset_ids)), dtype=np.float64)
        frequency = np.zeros(len(asset_ids), dtype=np.float64)

        # Drawn once, before the hazard loop, and from its own stream.
        # Once, because a bad year has to be bad for every asset and every
        # peril at the same time - drawing it per hazard would make the
        # perils independent again, which is the failure this exists to
        # fix. Its own stream, so that turning mixing on does not shift
        # every other random draw in the run and make the comparison
        # against a cv of zero unreadable.
        common = kernels.common_frequency_factor(
            cfg.n_sims,
            cfg.mixing.cv,
            np.random.default_rng((cfg.seed or 0) ^ 0x5F17),
        )

        for hazard in hazards:
            sub = (
                impact[impact["hazard"] == hazard]
                if hazard is not None and "hazard" in impact.columns
                else impact
            )
            if sub.empty:
                continue
            freq_h = sub.groupby("asset_id")["outage_probability"].mean()
            cols = np.array([index_of[a] for a in freq_h.index], dtype=np.int64)
            freq_vec = cfg.frequency_scale * kernels.annual_event_frequency(
                freq_h.to_numpy(),
                cap=cfg.frequency_cap_per_year,
            )
            frequency[cols] += freq_vec

            restoration, repair = cfg.severity_for(hazard)
            peril = kernels.simulate_annual_losses(
                freq_vec,
                capacity[cols],
                n_sims=cfg.n_sims,
                lmp_usd_mwh=lmp[cols],
                restoration_median_h=restoration.median_hours,
                restoration_beta=restoration.beta,
                restoration_max_h=restoration.max_hours,
                repair_fixed_usd=repair.fixed_usd,
                repair_per_mw_usd=repair.per_mw_usd,
                include_lost_revenue=cfg.include_lost_revenue,
                include_repair_cost=cfg.include_repair_cost,
                rng=rng,
                severity_cov=cfg.severity_cov,
                common_factor=common,
            )
            matrix[:, cols] += peril

        # Total annual frequency is capped once, after perils are summed.
        frequency = np.minimum(frequency, cfg.frequency_cap_per_year)
        portfolio = matrix.sum(axis=1)
        run_id = uuid.uuid4().hex

        asset_loss = pd.DataFrame(
            {
                "asset_id": asset_ids,
                "asset_type": asset_type,
                "capacity_mw": capacity,
                "expected_frequency": frequency,
                "aal_usd": matrix.mean(axis=0),
                "std_annual_loss_usd": matrix.std(axis=0),
                "p99_annual_loss_usd": np.percentile(matrix, 99, axis=0),
                "max_annual_loss_usd": matrix.max(axis=0),
            }
        )
        asset_loss = stamp_envelope(
            asset_loss,
            source="loss",
            model_version=self.model_version,
            config=cfg,
            run_id=run_id,
        )[_asset_cols(ASSET_LOSS_SCHEMA)]

        portfolio_loss = pd.DataFrame(
            {
                "sim_id": np.arange(cfg.n_sims, dtype=np.int64),
                "annual_loss_usd": portfolio,
            }
        )
        portfolio_loss = stamp_envelope(
            portfolio_loss,
            source="loss",
            model_version=self.model_version,
            config=cfg,
            run_id=run_id,
        )[_asset_cols(PORTFOLIO_LOSS_SCHEMA)]

        logger.info(
            "loss: %d assets, %d sims, portfolio AAL $%.0f",
            len(asset_ids),
            cfg.n_sims,
            float(portfolio.mean()),
        )
        return LossResult(
            asset_loss=asset_loss,
            portfolio_loss=portfolio_loss,
            portfolio_samples=portfolio,
            asset_samples=matrix,
            asset_ids=asset_ids,
        )

    def _empty(self) -> LossResult:
        return LossResult(
            asset_loss=pd.DataFrame(columns=_asset_cols(ASSET_LOSS_SCHEMA)),
            portfolio_loss=pd.DataFrame(columns=_asset_cols(PORTFOLIO_LOSS_SCHEMA)),
            portfolio_samples=np.zeros(0),
            asset_samples=np.zeros((0, 0)),
            asset_ids=[],
        )
