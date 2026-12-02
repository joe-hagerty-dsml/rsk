"""Tests for asset source readers + the registry pipeline.

Readers are exercised against small clipped fixtures laid out in the cache
directory structure (never live HTTP), mirroring the gridMET cache pattern.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sources.cache import SourceCache
from rsk.assets.config import AssetRegistryConfig, SourceFlags
from rsk.assets.pipeline import AssetRegistryPipeline
from rsk.assets.sources import HIFLDReader, WRIGlobalPowerPlantReader
from rsk.assets.sources.base import ASSET_FRAME_COLUMNS


@dataclass
class BBox:
    code: str
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float


RI = BBox("RI", -71.907, 41.095, -71.120, 42.019)


@pytest.fixture
def cache(tmp_path):
    """A SourceCache rooted at tmp_path with HIFLD + GPPD fixtures laid out."""
    root = tmp_path / "cache"
    (root / "hifld").mkdir(parents=True)
    (root / "wri_gppd").mkdir(parents=True)

    substations = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"ID": "s1", "MAX_VOLT": 345, "OWNER": "NatGrid"},
                "geometry": {"type": "Point", "coordinates": [-71.40, 41.80]},
            },
            {
                "type": "Feature",  # out of bbox -> filtered
                "properties": {"ID": "s2", "MAX_VOLT": 115},
                "geometry": {"type": "Point", "coordinates": [-99.0, 41.80]},
            },
        ],
    }
    (root / "hifld" / "substations.geojson").write_text(json.dumps(substations))

    lines = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"ID": "l1", "VOLTAGE": 230},
                "geometry": {"type": "LineString", "coordinates": [[-71.42, 41.80], [-71.38, 41.80]]},
            },
        ],
    }
    (root / "hifld" / "transmission_lines.geojson").write_text(json.dumps(lines))

    gppd = pd.DataFrame(
        {
            "gppd_idnr": ["G1"],
            "name": ["Plant1"],
            "capacity_mw": [120.0],
            "latitude": [41.7],
            "longitude": [-71.3],
            "primary_fuel": ["Gas"],
            "owner": ["Util"],
        }
    )
    gppd.to_csv(root / "wri_gppd" / "global_power_plant_database.csv", index=False)

    return SourceCache(root=root)


class TestHIFLDReader:
    def test_reads_and_filters_bbox(self, cache):
        frame = HIFLDReader(cache=cache).read(RI)
        assert list(frame.columns) == ASSET_FRAME_COLUMNS
        ids = set(frame["asset_id"])
        assert "hifld:substations:s1" in ids
        assert "hifld:transmission_lines:l1" in ids
        # s2 is outside RI bbox
        assert "hifld:substations:s2" not in ids

    def test_voltage_and_geometry_mapped(self, cache):
        frame = HIFLDReader(cache=cache).read(RI).set_index("asset_id")
        sub = frame.loc["hifld:substations:s1"]
        assert sub["voltage_kv"] == 345.0
        assert sub["geometry_type"] == "point"
        line = frame.loc["hifld:transmission_lines:l1"]
        assert line["geometry_type"] == "line"
        assert line["domain"] == "power"

    def test_missing_files_returns_empty(self, tmp_path):
        empty_cache = SourceCache(root=tmp_path / "empty")
        frame = HIFLDReader(cache=empty_cache).read(RI)
        assert frame.empty
        assert list(frame.columns) == ASSET_FRAME_COLUMNS

    def test_download_failure_degrades_to_empty(self, tmp_path):
        # download=True but the only configured service URL is invalid ->
        # the layer is skipped (no crash) and the frame is empty. Hermetic:
        # the bad scheme raises in requests before any network call.
        empty_cache = SourceCache(root=tmp_path / "empty")
        reader = HIFLDReader(
            cache=empty_cache,
            download=True,
            services={"transmission_lines": "not-a-valid-url"},
        )
        frame = reader.read(RI)
        assert frame.empty


class TestGPPDReader:
    def test_reads_generation(self, cache):
        frame = WRIGlobalPowerPlantReader(cache=cache).read(RI)
        assert len(frame) == 1
        row = frame.iloc[0]
        assert row["asset_id"] == "wri_gppd:G1"
        assert row["asset_type"] == "generation"
        assert row["capacity_mw"] == 120.0
        assert row["geometry_type"] == "point"

    def test_cached_file_used_even_with_download(self, cache):
        # download=True but the cache file is present -> no fetch, reads cache.
        frame = WRIGlobalPowerPlantReader(cache=cache, download=True).read(RI)
        assert len(frame) == 1

    def test_download_failure_degrades_to_empty(self, tmp_path):
        # Empty cache + invalid URL -> _download fails -> empty frame, no crash.
        empty_cache = SourceCache(root=tmp_path / "empty")
        reader = WRIGlobalPowerPlantReader(
            cache=empty_cache,
            download=True,
            url="not-a-valid-url",
        )
        frame = reader.read(RI)
        assert frame.empty


class TestAssetRegistryPipeline:
    def test_end_to_end(self, cache):
        config = AssetRegistryConfig(
            h3_resolution=9,
            sources=SourceFlags(hifld=True, wri_gppd=True),
        )
        tables = AssetRegistryPipeline(config).run(bbox=RI, cache=cache)
        registry = tables["asset_registry"]

        assert len(registry) == 3
        assert set(registry["asset_id"]) == {
            "hifld:substations:s1",
            "hifld:transmission_lines:l1",
            "wri_gppd:G1",
        }
        # voltage class derived
        reg = registry.set_index("asset_id")
        assert reg.loc["hifld:substations:s1", "voltage_class"] == "EHV"
        assert reg.loc["hifld:transmission_lines:l1", "voltage_class"] == "HV"
        # envelope stamped
        assert registry["run_id"].nunique() == 1
        assert (registry["canonical_crs"] == "EPSG:4326").all()

    def test_xref_weights_sum_to_one_per_asset(self, cache):
        config = AssetRegistryConfig(h3_resolution=9)
        tables = AssetRegistryPipeline(config).run(bbox=RI, cache=cache)
        sums = tables["asset_h3_xref"].groupby("asset_id")["weight"].sum()
        assert np.allclose(sums.values, 1.0)

    def test_xref_has_parent_resolutions(self, cache):
        config = AssetRegistryConfig(h3_resolution=9, parent_resolutions=[7, 8])
        tables = AssetRegistryPipeline(config).run(bbox=RI, cache=cache)
        xref = tables["asset_h3_xref"]
        assert xref["h3_res7"].notna().all()
        assert xref["h3_res8"].notna().all()

    def test_empty_sources_returns_empty_tables(self, tmp_path):
        empty_cache = SourceCache(root=tmp_path / "empty")
        tables = AssetRegistryPipeline().run(bbox=RI, cache=empty_cache)
        assert tables["asset_registry"].empty
        assert tables["asset_h3_xref"].empty
