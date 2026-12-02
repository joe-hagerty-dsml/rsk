"""Allocation pipeline: loss distribution → coherent capital + technical rates."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rsk.allocation import kernels
from rsk.allocation.config import AllocationConfig
from rsk.allocation.schemas import ASSET_RATE_SCHEMA, SUMMARY_SCHEMA
from rsk.loss.config import LossConfig
from rsk.schemas import stamp_envelope

logger = logging.getLogger(__name__)


@dataclass
class AllocationResult:
    asset_rate: pd.DataFrame
    summary: pd.DataFrame
    values: dict


def _cols(schema) -> list[str]:
    return [f.name for f in schema.fields]


class AllocationPipeline:
    """Euler capital allocation + analytical marginals → per-asset technical rates."""

    name = "allocation"

    def __init__(self, config: AllocationConfig | None = None) -> None:
        self.config = config or AllocationConfig()
        self.model_version = self.config.model_version

    def run(
        self,
        loss_result,
        registry: pd.DataFrame,
        *,
        loss_config: LossConfig | None = None,
        market: pd.DataFrame | None = None,
        asset_samples: np.ndarray | None = None,
    ) -> AllocationResult:
        """Allocate capital and price rates per asset.

        Args:
            loss_result: a ``rsk.loss.LossResult`` (``asset_samples``, ``asset_ids``,
                ``asset_loss``).
            registry: ``asset_registry`` (capacity / type).
            loss_config: the loss config used (for the analytical severity params).
            market: optional ``market.economic_exposure`` for per-asset LMP.
            asset_samples: correlated per-asset matrix to allocate on (else the
                independent ``loss_result.asset_samples``).
        """
        cfg = self.config
        lc = loss_config or LossConfig()
        samples = asset_samples if asset_samples is not None else loss_result.asset_samples
        samples = np.asarray(samples, dtype=np.float64)
        asset_ids = list(loss_result.asset_ids)
        if samples.size == 0 or samples.shape[1] == 0:
            return self._empty()

        al = loss_result.asset_loss.set_index("asset_id").reindex(asset_ids)
        frequency = pd.to_numeric(al["expected_frequency"], errors="coerce").fillna(0.0).to_numpy()
        aal_mc = pd.to_numeric(al["aal_usd"], errors="coerce").fillna(0.0).to_numpy()
        asset_type = al["asset_type"].to_numpy()
        cap_raw = pd.to_numeric(al["capacity_mw"], errors="coerce")
        exposure = cap_raw.fillna(cfg.default_exposure_mw).to_numpy()
        capacity = cap_raw.fillna(lc.default_capacity_mw).to_numpy()

        if market is not None and not market.empty and "lmp_usd_mwh" in market:
            lmp = (
                market.groupby("asset_id")["lmp_usd_mwh"]
                .mean()
                .reindex(asset_ids)
                .fillna(lc.lmp_usd_mwh)
                .to_numpy()
            )
        else:
            lmp = np.full(len(asset_ids), lc.lmp_usd_mwh, dtype=np.float64)

        # coherent Euler capital contributions (co-TVaR / co-VaR)
        cotvar = kernels.euler_tvar_allocation(samples, cfg.capital_alpha)
        covar = kernels.euler_var_allocation(samples, cfg.capital_alpha, cfg.var_band)

        # analytical marginals ∂AAL/∂·
        e_dur = kernels.expected_duration_h(lc.restoration.median_hours, lc.restoration.beta)
        marg = kernels.analytical_marginal_aal(
            frequency,
            capacity,
            lmp,
            e_duration_h=e_dur,
            repair_per_mw_usd=lc.repair.per_mw_usd,
            include_lost_revenue=lc.include_lost_revenue,
            include_repair_cost=lc.include_repair_cost,
        )

        # rates ($/MW-yr)
        pure_premium_rate = aal_mc / exposure
        risk_load = cfg.cost_of_capital * cotvar
        risk_load_rate = risk_load / exposure
        technical_rate = (pure_premium_rate + risk_load_rate) * (1.0 + cfg.expense_loading)
        run_id = uuid.uuid4().hex

        asset_rate = pd.DataFrame(
            {
                "asset_id": asset_ids,
                "asset_type": asset_type,
                "exposure_mw": exposure,
                "aal_usd": aal_mc,
                "capital_alloc_usd": cotvar,
                "covar_usd": covar,
                "pure_premium_rate": pure_premium_rate,
                "risk_load_rate": risk_load_rate,
                "technical_rate": technical_rate,
                "d_aal_d_frequency": marg["d_frequency"],
                "d_aal_d_capacity": marg["d_capacity"],
                "d_aal_d_lmp": marg["d_lmp"],
            }
        ).sort_values("technical_rate", ascending=False)
        asset_rate = stamp_envelope(
            asset_rate, source="allocation", model_version=self.model_version, config=cfg, run_id=run_id
        )[_cols(ASSET_RATE_SCHEMA)]

        port_tvar = float(
            samples.sum(axis=1)[
                samples.sum(axis=1) >= np.percentile(samples.sum(axis=1), 100 * cfg.capital_alpha)
            ].mean()
        )
        values = {
            "portfolio_tvar": port_tvar,
            "total_capital_allocated": float(cotvar.sum()),  # == portfolio TVaR (Euler)
            "euler_residual": float(cotvar.sum() - port_tvar),
            "total_aal": float(aal_mc.sum()),
            "total_technical_premium": float((technical_rate * exposure).sum()),
        }
        summary = stamp_envelope(
            pd.DataFrame({"metric": list(values), "value": list(values.values())}),
            source="allocation",
            model_version=self.model_version,
            config=cfg,
            run_id=run_id,
        )[_cols(SUMMARY_SCHEMA)]

        logger.info(
            "allocation: TVaR $%.0f (Euler residual $%.0f), total premium $%.0f",
            port_tvar,
            values["euler_residual"],
            values["total_technical_premium"],
        )
        return AllocationResult(asset_rate=asset_rate, summary=summary, values=values)

    def _empty(self) -> AllocationResult:
        return AllocationResult(
            asset_rate=pd.DataFrame(columns=_cols(ASSET_RATE_SCHEMA)),
            summary=pd.DataFrame(columns=_cols(SUMMARY_SCHEMA)),
            values={},
        )
