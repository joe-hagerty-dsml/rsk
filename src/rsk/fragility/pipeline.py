"""Fragility pipeline (L4b): inherited hazard index -> asset-level impact.

Consumes the per-asset-per-day inherited index from
:func:`rsk.assets.registry.inherit_hazard` (joined with the asset
registry for class attributes) and produces ``impact.asset_impact``: outage
probability, capacity derate, and flow reduction, with a confidence carried
through from coverage. Pure pandas/numpy.
"""

from __future__ import annotations

import hashlib
import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation.uncertainty.confidence import (
    default_hazard_confidence,
)
from rsk.fragility import kernels
from rsk.fragility.config import FragilityConfig
from rsk.fragility.schemas import ASSET_IMPACT_SCHEMA

logger = logging.getLogger(__name__)

_CANONICAL_CRS = "EPSG:4326"
#: Stable index column produced by inherit_hazard(out_col=...) for impact runs.
DEFAULT_INDEX_COL = "asset_hazard_index"
#: Registry attributes needed to resolve a fragility curve.
_CLASS_COLS = ["asset_type", "asset_subtype", "voltage_class"]


def _impact_columns() -> list[str]:
    return [f.name for f in ASSET_IMPACT_SCHEMA.fields]


class FragilityPipeline:
    """Translate inherited hazard indices into asset-level impact."""

    name = "asset_impact"

    def __init__(self, config: FragilityConfig | None = None) -> None:
        self.config = config or FragilityConfig()
        self.model_version = self.config.model_version

    def run(
        self,
        asset_hazard: pd.DataFrame,
        registry: pd.DataFrame,
        *,
        hazard: str,
        index_col: str = DEFAULT_INDEX_COL,
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Compute impact for one hazard.

        Args:
            asset_hazard: Output of ``inherit_hazard`` — ``asset_id``,
                ``date_col``, ``index_col`` and (optionally) ``coverage``.
            registry: ``asset_registry`` providing per-asset class attributes.
            hazard: Hazard key (e.g. ``"wind"``) used for curve resolution.
            index_col: Column holding the inherited hazard index.
            date_col: Per-day column.

        Returns:
            An ``impact.asset_impact`` frame (one row per asset-day).
        """
        if asset_hazard.empty:
            return self._empty()

        df = asset_hazard.merge(
            registry[["asset_id", *_CLASS_COLS]].drop_duplicates("asset_id"),
            on="asset_id",
            how="left",
        )
        index = df[index_col].to_numpy(dtype=np.float64)
        outage = np.zeros(len(df), dtype=np.float64)
        derate = np.zeros(len(df), dtype=np.float64)
        flow = np.zeros(len(df), dtype=np.float64)

        # Resolve curves once per distinct asset class, then apply by mask.
        classes = df[_CLASS_COLS].drop_duplicates()
        for _, cls in classes.iterrows():
            funcs = self.config.resolve(
                hazard,
                cls["asset_type"],
                cls["asset_subtype"],
                cls["voltage_class"],
            )
            mask = np.ones(len(df), dtype=bool)
            for col in _CLASS_COLS:
                mask &= _eq_with_nan(df[col].to_numpy(), cls[col])
            sub_idx = index[mask]
            outage[mask] = kernels.outage_probability(
                sub_idx,
                funcs.fragility.median,
                funcs.fragility.beta,
            )
            derate[mask] = kernels.derate_fraction(
                sub_idx,
                funcs.derate.xs,
                funcs.derate.ys,
            )
            flow[mask] = kernels.flow_reduction(
                sub_idx,
                funcs.flow.xs,
                funcs.flow.ys,
            )

        coverage = (
            df["coverage"].to_numpy(dtype=np.float64)
            if "coverage" in df.columns
            else np.ones(len(df), dtype=np.float64)
        )
        confidence = default_hazard_confidence(coverage)

        run_id = uuid.uuid4().hex
        config_version = self._config_version()
        ts = pd.Timestamp.now("UTC")

        out = pd.DataFrame(
            {
                "asset_id": df["asset_id"].to_numpy(),
                "date": df[date_col].to_numpy(),
                "hazard": hazard,
                "asset_hazard_index": index,
                "outage_probability": outage,
                "derate_fraction": derate,
                "flow_reduction": flow,
                "coverage": coverage,
                "impact_confidence": confidence,
                "canonical_crs": _CANONICAL_CRS,
                "source": "fragility",
                "quality_flag": "ok",
                "model_version": self.model_version,
                "config_version": config_version,
                "run_id": run_id,
                "processing_timestamp": ts,
            }
        )
        logger.info("fragility[%s]: %d asset-days", hazard, len(out))
        return out[_impact_columns()].reset_index(drop=True)

    def _empty(self) -> pd.DataFrame:
        return pd.DataFrame(columns=_impact_columns())

    def _config_version(self) -> str:
        payload = self.config.model_dump_json()
        return hashlib.sha1(payload.encode()).hexdigest()[:12]


def _eq_with_nan(values: np.ndarray, target) -> np.ndarray:
    """Element-wise equality treating NaN/None == NaN/None as True."""
    if target is None or (isinstance(target, float) and np.isnan(target)):
        return pd.isna(values)
    return values == target
