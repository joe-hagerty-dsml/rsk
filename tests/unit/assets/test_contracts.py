"""Tests for assets.* schema registration and structure."""

from __future__ import annotations

import rsk.assets.contracts  # noqa: F401  (registers schemas)
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestAssetSchemaRegistration:
    def test_tables_registered(self):
        schemas = list_schemas("assets")
        assert "assets.asset_registry" in schemas
        assert "assets.asset_h3_xref" in schemas

    def test_registry_has_entity_and_geometry_fields(self):
        names = [f.name for f in get_schema("assets", "asset_registry").fields]
        for col in (
            "asset_id",
            "domain",
            "asset_type",
            "geometry_type",
            "geometry_wkt",
            "centroid_lat",
            "centroid_lon",
            "voltage_kv",
            "pressure_class_psig",
            "voltage_class",
            "attributes_json",
        ):
            assert col in names

    def test_registry_has_metadata_envelope(self):
        names = [f.name for f in get_schema("assets", "asset_registry").fields]
        for col in (
            "canonical_crs",
            "source",
            "quality_flag",
            "model_version",
            "config_version",
            "run_id",
            "processing_timestamp",
        ):
            assert col in names

    def test_xref_uses_canonical_cell_column(self):
        names = [f.name for f in get_schema("assets", "asset_h3_xref").fields]
        assert "h3_index_res9" in names  # reuse the platform's canonical name
        assert "weight" in names
        assert "h3_res7" in names
        assert "h3_res8" in names
