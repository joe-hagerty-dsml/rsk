"""Abstract base for energy-asset source readers.

Asset sources are spatial-only (keyed by a bounding box, not a time window),
so this base is a lighter sibling of ``sources.base.SourceReader``. It reuses
the same on-disk :class:`SourceCache` and emits the canonical long asset frame
defined by :data:`ASSET_FRAME_COLUMNS`.

Readers read from a local file (an explicit ``source_path`` or the cache);
live HTTP download wiring is best-effort and source-specific. A reader that
finds no data returns an empty canonical frame so the pipeline can still run
with whatever sources are available.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod

import pandas as pd

from hazard_platform.sources.cache import SourceCache

logger = logging.getLogger(__name__)

#: Columns of the canonical long asset frame (pre-snapping, pre-envelope).
ASSET_FRAME_COLUMNS: list[str] = [
    "asset_id",
    "domain",
    "asset_type",
    "asset_subtype",
    "geometry_type",
    "geometry_wkt",
    "centroid_lat",
    "centroid_lon",
    "voltage_kv",
    "pressure_class_psig",
    "capacity_mw",
    "capacity_mmcfd",
    "fuel_type",
    "operator",
    "attributes_json",
    "source",
]


def empty_asset_frame() -> pd.DataFrame:
    """Return an empty frame with the canonical asset columns."""
    return pd.DataFrame(columns=ASSET_FRAME_COLUMNS)


def coerce_asset_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Ensure all canonical columns exist, stamp ``source``, drop extras."""
    out = df.copy()
    for col in ASSET_FRAME_COLUMNS:
        if col not in out.columns:
            out[col] = None
    out["source"] = source
    return out[ASSET_FRAME_COLUMNS]


def dumps_attrs(properties: dict) -> str:
    """Serialize source-specific properties to a compact JSON string."""
    return json.dumps(
        {k: v for k, v in properties.items() if v is not None},
        sort_keys=True, default=str,
    )


class AssetSourceReader(ABC):
    """Common contract for every energy-asset source reader."""

    #: Short slug used as cache subdirectory + provenance stamp.
    source_name: str = "unknown"

    def __init__(self, cache: SourceCache | None = None) -> None:
        self.cache = cache or SourceCache.from_env()

    def read(self, bbox) -> pd.DataFrame:
        """Fetch (from path/cache) and return the canonical long asset frame.

        Args:
            bbox: Any object exposing ``min_lon/min_lat/max_lon/max_lat``
                (e.g. ``StateBBox`` or ``config.models.BoundingBox``).
        """
        artefact = self._fetch(bbox)
        if artefact is None:
            logger.warning("%s: no data found; returning empty frame", self.source_name)
            return empty_asset_frame()
        frame = self._to_asset_frame(artefact, bbox)
        return coerce_asset_frame(frame, self.source_name)

    @abstractmethod
    def _fetch(self, bbox):
        """Load the raw artefact (GeoDataFrame / DataFrame) or None if absent."""

    @abstractmethod
    def _to_asset_frame(self, artefact, bbox) -> pd.DataFrame:
        """Map the raw artefact to the canonical long asset frame."""


def within_bbox(lon: float, lat: float, bbox) -> bool:
    """True if ``(lon, lat)`` falls inside ``bbox``."""
    return (
        bbox.min_lon <= lon <= bbox.max_lon
        and bbox.min_lat <= lat <= bbox.max_lat
    )
