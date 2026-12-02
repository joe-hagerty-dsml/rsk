"""Tests for adapter impact.network_consequence schema registration."""

from __future__ import annotations

import rsk.adapters.contracts  # noqa: F401  (registers schemas)
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestNetworkConsequenceSchema:
    def test_registered(self):
        assert "impact.network_consequence" in list_schemas("impact")

    def test_fields(self):
        names = [f.name for f in get_schema("impact", "network_consequence").fields]
        for col in (
            "date",
            "hazard",
            "domain",
            "solver",
            "n_outaged",
            # power-domain
            "available_capacity_mw",
            "demand_mw",
            "load_not_served_mw",
            "max_line_loading_pct",
            # gas-domain
            "available_throughput_mmcfd",
            "demand_mmcfd",
            "throughput_not_served_mmcfd",
            "min_pressure_ratio",
            # cross-domain
            "service_not_served_fraction",
            "converged",
            "network_confidence",
        ):
            assert col in names

    def test_metadata_envelope(self):
        names = [f.name for f in get_schema("impact", "network_consequence").fields]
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
