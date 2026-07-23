"""Open-data asset source readers.

Phase 1 ships HIFLD (power substations / transmission lines / plants and gas
pipelines / LNG) and the WRI Global Power Plant Database (generation). Each
reader returns the canonical long asset frame the registry pipeline snaps to
the H3 grid. Later phases add PUDL, EIA-860/923, PHMSA and OpenStreetMap.
"""

from __future__ import annotations

from rsk.assets.sources.base import (
    ASSET_FRAME_COLUMNS,
    AssetSourceReader,
)
from rsk.assets.sources.gppd import WRIGlobalPowerPlantReader
from rsk.assets.sources.hifld import HIFLDReader

__all__ = [
    "ASSET_FRAME_COLUMNS",
    "AssetSourceReader",
    "HIFLDReader",
    "WRIGlobalPowerPlantReader",
]
