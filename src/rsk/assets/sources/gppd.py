"""WRI Global Power Plant Database (GPPD) asset reader.

GPPD is a single open CSV of ~35k power plants worldwide with location,
capacity, primary fuel and owner. This reader filters to the bounding box and
maps each plant to a canonical point asset.

The CSV is passed via ``csv_path`` or discovered at
``$HZRD_CACHE_DIR/wri_gppd/global_power_plant_database.csv``.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pandas as pd

from rsk.assets.sources.base import (
    AssetSourceReader,
    dumps_attrs,
    empty_asset_frame,
    within_bbox,
)

logger = logging.getLogger(__name__)

#: GPPD primary_fuel -> coarse asset_subtype hint.
_BESS_FUELS = {"storage", "battery"}

#: Stable WRI mirror of the Global Power Plant Database CSV.
GPPD_URL = (
    "https://raw.githubusercontent.com/wri/global-power-plant-database/"
    "master/output_database/global_power_plant_database.csv"
)


class WRIGlobalPowerPlantReader(AssetSourceReader):
    """Reader for the WRI Global Power Plant Database CSV.

    Reads from an explicit ``csv_path`` or the cache. When ``download`` is set
    and the cache file is absent, the CSV is fetched once from the stable WRI
    mirror (atomic write) so a networked run gets real generation assets.
    """

    source_name = "wri_gppd"

    def __init__(
        self,
        csv_path: str | Path | None = None,
        cache=None,
        *,
        download: bool = False,
        url: str = GPPD_URL,
    ) -> None:
        super().__init__(cache=cache)
        self.csv_path = Path(csv_path) if csv_path else None
        self.download = download
        self.url = url

    def _default_path(self) -> Path:
        return self.cache.root / "wri_gppd" / "global_power_plant_database.csv"

    def _resolve_path(self) -> Path | None:
        if self.csv_path and self.csv_path.exists():
            return self.csv_path
        default = self._default_path()
        if default.exists():
            return default
        if self.download:
            return self._download(default)
        return None

    def _download(self, dest: Path) -> Path | None:
        """Fetch the GPPD CSV to ``dest`` atomically; None on failure."""
        import requests

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".csv.partial")
        try:
            logger.info("wri_gppd: downloading %s", self.url)
            with requests.get(self.url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        fh.write(chunk)
            shutil.move(str(tmp), str(dest))
            return dest
        except Exception as exc:  # pragma: no cover - network guard
            logger.warning("wri_gppd: download failed (%s)", exc)
            tmp.unlink(missing_ok=True)
            return None

    def _fetch(self, bbox) -> pd.DataFrame | None:
        path = self._resolve_path()
        if path is None:
            return None
        try:
            return pd.read_csv(path, low_memory=False)
        except Exception as exc:  # pragma: no cover - corrupt file guard
            logger.warning("wri_gppd: failed reading %s (%s)", path, exc)
            return None

    def _to_asset_frame(self, artefact: pd.DataFrame, bbox) -> pd.DataFrame:
        df = artefact
        needed = {"latitude", "longitude"}
        if not needed.issubset(df.columns):
            logger.warning("wri_gppd: missing lat/lon columns; skipping")
            return empty_asset_frame()

        in_box = df[
            df["longitude"].between(bbox.min_lon, bbox.max_lon)
            & df["latitude"].between(bbox.min_lat, bbox.max_lat)
        ]
        records: list[dict] = []
        for idx, row in in_box.iterrows():
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            if not within_bbox(lon, lat, bbox):
                continue
            fuel = row.get("primary_fuel")
            subtype = (
                "bess" if isinstance(fuel, str) and fuel.lower() in _BESS_FUELS
                else "power_plant"
            )
            asset_type = "der" if subtype == "bess" else "generation"
            gppd_id = row.get("gppd_idnr") or row.get("name") or f"row{idx}"
            records.append({
                "asset_id": f"wri_gppd:{gppd_id}",
                "domain": "power",
                "asset_type": asset_type,
                "asset_subtype": subtype,
                "geometry_type": "point",
                "geometry_wkt": f"POINT ({lon} {lat})",
                "centroid_lat": lat,
                "centroid_lon": lon,
                "capacity_mw": _safe_float(row.get("capacity_mw")),
                "fuel_type": fuel if isinstance(fuel, str) else None,
                "operator": _str_or_none(row.get("owner")),
                "attributes_json": dumps_attrs(row.to_dict()),
            })
        if not records:
            return empty_asset_frame()
        return pd.DataFrame.from_records(records)


def _safe_float(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(f) else f


def _str_or_none(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return str(value)
