"""Market / economic-exposure pipeline (L4d).

Joins ``impact.asset_impact`` with per-asset capacity (from the registry) and a
daily LMP series, then computes dollar-risk and a reliability-exposure score.
Pure pandas/numpy; depends only on the Phase-2 impact output, so it ships
independently of any network simulator.
"""

from __future__ import annotations

import hashlib
import logging
import uuid

import numpy as np
import pandas as pd

from rsk.market import kernels
from rsk.market.config import MarketConfig
from rsk.market.lmp import ConstantLMPProvider, LMPProvider
from rsk.market.schemas import ECONOMIC_EXPOSURE_SCHEMA

logger = logging.getLogger(__name__)

_CANONICAL_CRS = "EPSG:4326"


def _exposure_columns() -> list[str]:
    return [f.name for f in ECONOMIC_EXPOSURE_SCHEMA.fields]


class MarketExposurePipeline:
    """Translate asset impact into dollar-risk + reliability exposure."""

    name = "economic_exposure"

    def __init__(self, config: MarketConfig | None = None) -> None:
        self.config = config or MarketConfig()
        self.model_version = self.config.model_version

    def run(
        self,
        impact_df: pd.DataFrame,
        registry: pd.DataFrame,
        *,
        lmp_provider: LMPProvider | None = None,
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Compute economic exposure for one hazard's impact frame.

        Args:
            impact_df: ``impact.asset_impact`` rows (per asset per day).
            registry: ``asset_registry`` providing per-asset ``capacity_mw``.
            lmp_provider: Daily LMP source; defaults to a flat config LMP.
            date_col: Per-day column.

        Returns:
            A ``market.economic_exposure`` frame.
        """
        if impact_df.empty:
            return self._empty()
        provider = lmp_provider or ConstantLMPProvider(self.config.default_lmp_usd_mwh)

        df = impact_df.merge(
            registry[["asset_id", "capacity_mw"]].drop_duplicates("asset_id"),
            on="asset_id",
            how="left",
        )
        capacity = pd.to_numeric(df["capacity_mw"], errors="coerce").to_numpy(dtype=np.float64)
        outage = df["outage_probability"].to_numpy(dtype=np.float64)
        derate = df["derate_fraction"].to_numpy(dtype=np.float64)
        lmp = provider.daily_lmp(df[date_col])

        energy = kernels.energy_at_risk_mwh(
            capacity,
            outage,
            derate,
            self.config.hours_at_risk_per_day,
        )
        risk = kernels.dollar_risk(energy, lmp)
        w = self.config.reliability_weights
        reliability = kernels.reliability_score(
            outage,
            derate,
            w_outage=w.outage,
            w_derate=w.derate,
        )

        hazard = df["hazard"] if "hazard" in df.columns else pd.Series(["unknown"] * len(df))
        run_id = uuid.uuid4().hex
        out = pd.DataFrame(
            {
                "asset_id": df["asset_id"].to_numpy(),
                "date": df[date_col].to_numpy(),
                "hazard": hazard.to_numpy(),
                "capacity_mw": capacity,
                "outage_probability": outage,
                "derate_fraction": derate,
                "energy_at_risk_mwh": energy,
                "lmp_usd_mwh": lmp,
                "dollar_risk": risk,
                "reliability_score": reliability,
                "canonical_crs": _CANONICAL_CRS,
                "source": "market",
                "quality_flag": "ok",
                "model_version": self.model_version,
                "config_version": self._config_version(),
                "run_id": run_id,
                "processing_timestamp": pd.Timestamp.now("UTC"),
            }
        )
        logger.info(
            "market: %d asset-days, total $%.0f at risk",
            len(out),
            float(out["dollar_risk"].sum()),
        )
        return out[_exposure_columns()].reset_index(drop=True)

    def _empty(self) -> pd.DataFrame:
        return pd.DataFrame(columns=_exposure_columns())

    def _config_version(self) -> str:
        return hashlib.sha1(self.config.model_dump_json().encode()).hexdigest()[:12]
