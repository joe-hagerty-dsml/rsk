"""Tests for impact.* schema registration."""

from __future__ import annotations

import rsk.fragility.contracts  # noqa: F401  (registers schemas)
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestImpactSchemaRegistration:
    def test_table_registered(self):
        assert "impact.asset_impact" in list_schemas("impact")

    def test_impact_fields(self):
        names = [f.name for f in get_schema("impact", "asset_impact").fields]
        for col in (
            "asset_id",
            "date",
            "hazard",
            "asset_hazard_index",
            "outage_probability",
            "derate_fraction",
            "flow_reduction",
            "coverage",
            "impact_confidence",
        ):
            assert col in names

    def test_impact_metadata_envelope(self):
        names = [f.name for f in get_schema("impact", "asset_impact").fields]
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
