"""HIFLD (Homeland Infrastructure Foundation-Level Data) asset reader.

HIFLD publishes open layers for US energy infrastructure: electric substations,
transmission lines, power plants, plus natural-gas pipelines and LNG facilities,
served as ArcGIS FeatureServers. This reader maps each layer to the canonical
asset frame.

Each layer is read from a local GeoJSON (``layer_paths`` or
``$HZRD_CACHE_DIR/hifld/<layer>.geojson``). When ``download`` is set and a layer
file is absent, the layer is fetched bbox-clipped from its ArcGIS FeatureServer
(:data:`HIFLD_SERVICES`) and cached as GeoJSON.

NOTE: HIFLD's published service URLs have changed repeatedly over the years.
:data:`HIFLD_SERVICES` holds best-known defaults; override them via the asset
config (``hifld_services``) if a layer 404s. Every fetch logs its exact URL, and
any failure degrades to skipping that layer (the run continues).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd

from rsk.assets.sources.base import (
    AssetSourceReader,
    dumps_attrs,
    empty_asset_frame,
    within_bbox,
)

logger = logging.getLogger(__name__)

#: HIFLD ArcGIS FeatureServer layer-0 endpoints, keyed by the cache-file slug.
#:
#: Only ``transmission_lines`` is shipped as a *verified* default (it returns
#: real geometry + voltage for any US bbox from the HIFLD Open org). Substations,
#: power plants, and gas/LNG are not published under this org and their current
#: service URLs vary — supply them via the asset config ``hifld_services`` (or
#: drop GeoJSON into ``$HZRD_CACHE_DIR/hifld/<layer>.geojson``). Generation comes
#: from the WRI GPPD reader, so the registry is well-populated without them.
_HIFLD_ORG = "https://services1.arcgis.com/Hp6G80Pky0om7QvQ/arcgis/rest/services"
HIFLD_SERVICES: dict[str, str] = {
    "transmission_lines": f"{_HIFLD_ORG}/Electric_Power_Transmission_Lines/FeatureServer/0",
}

#: ArcGIS query page size (services typically cap at ~1000-2000 per request).
_ARCGIS_PAGE = 1000


def _arcgis_fetch_geojson(service_url: str, bbox, dest: Path) -> Path | None:
    """Download a bbox-clipped ArcGIS FeatureServer layer to ``dest`` as GeoJSON.

    Pages through ``resultOffset`` until the layer is exhausted. Returns ``dest``
    on success (even if zero features), or ``None`` on any error.
    """
    import requests

    envelope = f"{bbox.min_lon},{bbox.min_lat},{bbox.max_lon},{bbox.max_lat}"
    base_params = {
        "where": "1=1",
        "outFields": "*",
        "f": "geojson",
        "returnGeometry": "true",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "outSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "geometry": envelope,
        "resultRecordCount": _ARCGIS_PAGE,
    }
    features: list[dict] = []
    offset = 0
    try:
        while True:
            params = dict(base_params, resultOffset=offset)
            logger.info("hifld: GET %s/query offset=%d", service_url, offset)
            resp = requests.get(f"{service_url}/query", params=params, timeout=120)
            resp.raise_for_status()
            payload = resp.json()
            if "error" in payload:
                raise RuntimeError(payload["error"])
            page = payload.get("features", [])
            features.extend(page)
            if len(page) < _ARCGIS_PAGE:
                break
            offset += len(page)
            if offset > 500_000:  # safety stop for pathological services
                logger.warning("hifld: stopping paging at %d features", offset)
                break
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
        logger.info("hifld: wrote %d features -> %s", len(features), dest)
        return dest
    except Exception as exc:  # pragma: no cover - network guard
        logger.warning("hifld: fetch failed for %s (%s); skipping layer", service_url, exc)
        return None


@dataclass(frozen=True)
class _LayerSpec:
    domain: str
    asset_type: str
    asset_subtype: str
    geometry_type: str
    #: Candidate property names (case-insensitive) for each canonical attribute.
    voltage_fields: tuple[str, ...] = ()
    capacity_mw_fields: tuple[str, ...] = ()
    pressure_fields: tuple[str, ...] = ()
    operator_fields: tuple[str, ...] = ("OWNER", "OPERATOR", "NAME", "OWNER_NAME")
    fuel_fields: tuple[str, ...] = ("PRIM_FUEL", "PRIMSOURCE", "FUEL")
    id_fields: tuple[str, ...] = ("ID", "OBJECTID", "GLOBALID")


#: Supported HIFLD layers keyed by the slug used for file discovery.
LAYER_SPECS: dict[str, _LayerSpec] = {
    "substations": _LayerSpec(
        domain="power",
        asset_type="transmission",
        asset_subtype="substation",
        geometry_type="point",
        voltage_fields=("MAX_VOLT", "VOLTAGE", "MAXVOLT"),
    ),
    "transmission_lines": _LayerSpec(
        domain="power",
        asset_type="transmission",
        asset_subtype="overhead_line",
        geometry_type="line",
        voltage_fields=("VOLTAGE", "VOLT_CLASS", "MAX_VOLT"),
    ),
    "power_plants": _LayerSpec(
        domain="power",
        asset_type="generation",
        asset_subtype="power_plant",
        geometry_type="point",
        capacity_mw_fields=("TOTAL_MW", "WINTER_CAP", "SUMMER_CAP", "MW"),
    ),
    "gas_pipelines": _LayerSpec(
        domain="gas",
        asset_type="transmission",
        asset_subtype="pipeline_segment",
        geometry_type="line",
        pressure_fields=("MAXPRESS", "PRESSURE", "MAOP"),
    ),
    "lng": _LayerSpec(
        domain="gas",
        asset_type="lng",
        asset_subtype="lng_terminal",
        geometry_type="point",
    ),
}


def _ci_get(row: dict, candidates: tuple[str, ...]):
    """Case-insensitive lookup of the first present candidate key."""
    lower = {str(k).lower(): v for k, v in row.items()}
    for cand in candidates:
        v = lower.get(cand.lower())
        if v is not None and v != "":
            return v
    return None


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class HIFLDReader(AssetSourceReader):
    """Reader for HIFLD open energy-infrastructure GeoJSON layers."""

    source_name = "hifld"

    def __init__(
        self,
        layer_paths: dict[str, str | Path] | None = None,
        cache=None,
        *,
        download: bool = False,
        services: dict[str, str] | None = None,
    ) -> None:
        super().__init__(cache=cache)
        self.layer_paths = {k: Path(v) for k, v in (layer_paths or {}).items()}
        self.download = download
        self.services = {**HIFLD_SERVICES, **(services or {})}
        self._bbox = None  # set per read() so _path_for_layer can fetch

    def _path_for_layer(self, layer: str) -> Path | None:
        if layer in self.layer_paths:
            return self.layer_paths[layer]
        candidate = self.cache.root / "hifld" / f"{layer}.geojson"
        if candidate.exists():
            return candidate
        if self.download and self._bbox is not None and layer in self.services:
            return _arcgis_fetch_geojson(self.services[layer], self._bbox, candidate)
        return None

    def _fetch(self, bbox) -> dict[str, gpd.GeoDataFrame] | None:
        self._bbox = bbox
        frames: dict[str, gpd.GeoDataFrame] = {}
        for layer in LAYER_SPECS:
            path = self._path_for_layer(layer)
            if path is None or not Path(path).exists():
                continue
            try:
                gdf = gpd.read_file(path)
            except Exception as exc:  # pragma: no cover - corrupt file guard
                logger.warning("hifld: failed reading %s (%s)", path, exc)
                continue
            if not gdf.empty:
                frames[layer] = gdf
        return frames or None

    def _to_asset_frame(self, artefact, bbox) -> pd.DataFrame:
        records: list[dict] = []
        for layer, gdf in artefact.items():
            spec = LAYER_SPECS[layer]
            if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs(4326)
            for i, feat in gdf.iterrows():
                geom = feat.geometry
                if geom is None or geom.is_empty:
                    continue
                centroid = geom.centroid
                if not within_bbox(centroid.x, centroid.y, bbox):
                    continue
                props = {k: v for k, v in feat.items() if k != gdf.geometry.name}
                raw_id = _ci_get(props, spec.id_fields) or i
                records.append(
                    {
                        "asset_id": f"hifld:{layer}:{raw_id}",
                        "domain": spec.domain,
                        "asset_type": spec.asset_type,
                        "asset_subtype": spec.asset_subtype,
                        "geometry_type": spec.geometry_type,
                        "geometry_wkt": geom.wkt,
                        "centroid_lat": float(centroid.y),
                        "centroid_lon": float(centroid.x),
                        "voltage_kv": _to_float(_ci_get(props, spec.voltage_fields)),
                        "pressure_class_psig": _to_float(_ci_get(props, spec.pressure_fields)),
                        "capacity_mw": _to_float(_ci_get(props, spec.capacity_mw_fields)),
                        "capacity_mmcfd": None,
                        "fuel_type": _ci_get(props, spec.fuel_fields),
                        "operator": _ci_get(props, spec.operator_fields),
                        "attributes_json": dumps_attrs(props),
                    }
                )
        if not records:
            return empty_asset_frame()
        return pd.DataFrame.from_records(records)
