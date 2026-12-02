"""Asset registry pipeline (L4a).

Reads enabled open-data sources, snaps every asset onto the canonical H3 grid,
and emits the two registry tables (``asset_registry`` + ``asset_h3_xref``) with
the canonical metadata envelope. Pure pandas/numpy; Spark/Delta publishing is
handled by the orchestration/jobs layer, exactly like the hazard pipelines.
"""

from __future__ import annotations

import hashlib
import logging
import uuid

import h3
import pandas as pd
from shapely import wkt as shapely_wkt

from rsk.assets.config import AssetRegistryConfig
from rsk.assets.schemas import (
    ASSET_H3_XREF_SCHEMA,
    ASSET_REGISTRY_SCHEMA,
)
from rsk.assets.snapping import snap_geometry
from rsk.assets.sources import (
    HIFLDReader,
    WRIGlobalPowerPlantReader,
)

logger = logging.getLogger(__name__)

_CANONICAL_CRS = "EPSG:4326"


def _registry_columns() -> list[str]:
    return [f.name for f in ASSET_REGISTRY_SCHEMA.fields]


def _xref_columns() -> list[str]:
    return [f.name for f in ASSET_H3_XREF_SCHEMA.fields]


class AssetRegistryPipeline:
    """Ingest + snap energy assets into the two registry tables."""

    name = "asset_registry"

    def __init__(self, config: AssetRegistryConfig | None = None) -> None:
        self.config = config or AssetRegistryConfig()
        self.model_version = self.config.model_version

    # -- public API --------------------------------------------------------
    def run(self, *, bbox, cache=None) -> dict[str, pd.DataFrame]:
        """Build the registry for a bounding box.

        Args:
            bbox: Object exposing ``min_lon/min_lat/max_lon/max_lat``.
            cache: Optional :class:`SourceCache` shared with readers.

        Returns:
            ``{"asset_registry": df, "asset_h3_xref": df}``.
        """
        raw = self._read_sources(bbox, cache)
        run_id = uuid.uuid4().hex
        config_version = self._config_version()
        ts = pd.Timestamp.now("UTC")

        registry = self._build_registry(raw, run_id, config_version, ts)
        xref = self._build_xref(registry, run_id, config_version, ts)
        logger.info(
            "asset registry: %d assets, %d asset/cell pairs",
            len(registry),
            len(xref),
        )
        return {"asset_registry": registry, "asset_h3_xref": xref}

    # -- internals ---------------------------------------------------------
    def _read_sources(self, bbox, cache) -> pd.DataFrame:
        flags = self.config.sources
        readers = []
        if flags.hifld:
            readers.append(
                HIFLDReader(
                    cache=cache,
                    download=self.config.download_sources,
                    services=self.config.hifld_services,
                )
            )
        if flags.wri_gppd:
            readers.append(
                WRIGlobalPowerPlantReader(
                    cache=cache,
                    download=self.config.download_sources,
                )
            )
        # PUDL / EIA-860 / PHMSA / OSM readers land in later phases.

        frames = [r.read(bbox) for r in readers]
        frames = [f for f in frames if not f.empty]
        if not frames:
            from rsk.assets.sources.base import empty_asset_frame

            return empty_asset_frame()
        merged = pd.concat(frames, ignore_index=True)
        # Source-prefixed ids are already unique; guard against repeats.
        return merged.drop_duplicates(subset="asset_id").reset_index(drop=True)

    def _build_registry(
        self,
        raw: pd.DataFrame,
        run_id: str,
        config_version: str,
        ts,
    ) -> pd.DataFrame:
        df = raw.copy()
        bins = self.config.voltage_bins
        df["voltage_class"] = df["voltage_kv"].apply(bins.classify)
        df["canonical_crs"] = _CANONICAL_CRS
        df["quality_flag"] = "ok"
        df["model_version"] = self.model_version
        df["config_version"] = config_version
        df["run_id"] = run_id
        df["processing_timestamp"] = ts
        for col in _registry_columns():
            if col not in df.columns:
                df[col] = None
        return df[_registry_columns()].reset_index(drop=True)

    def _build_xref(
        self,
        registry: pd.DataFrame,
        run_id: str,
        config_version: str,
        ts,
    ) -> pd.DataFrame:
        cfg = self.config
        records: list[dict] = []
        for _, asset in registry.iterrows():
            try:
                geom = shapely_wkt.loads(asset["geometry_wkt"])
            except Exception as exc:  # pragma: no cover - malformed wkt guard
                logger.warning(
                    "skip asset %s: bad geometry (%s)",
                    asset["asset_id"],
                    exc,
                )
                continue
            pairs = snap_geometry(
                geom,
                cfg.h3_resolution,
                computation_crs=cfg.computation_crs,
                min_weight=cfg.min_weight,
            )
            for cell, weight in pairs:
                rec = {
                    "asset_id": asset["asset_id"],
                    "h3_index_res9": cell,
                    "weight": float(weight),
                }
                for res in cfg.parent_resolutions:
                    rec[f"h3_res{res}"] = h3.cell_to_parent(cell, res)
                records.append(rec)

        df = pd.DataFrame.from_records(records)
        if df.empty:
            df = pd.DataFrame(columns=["asset_id", "h3_index_res9", "weight"])
        df["source"] = "asset_registry"
        df["canonical_crs"] = _CANONICAL_CRS
        df["quality_flag"] = "ok"
        df["model_version"] = self.model_version
        df["config_version"] = config_version
        df["run_id"] = run_id
        df["processing_timestamp"] = ts
        for col in _xref_columns():
            if col not in df.columns:
                df[col] = None
        return df[_xref_columns()].reset_index(drop=True)

    def _config_version(self) -> str:
        payload = self.config.model_dump_json()
        return hashlib.sha1(payload.encode()).hexdigest()[:12]
