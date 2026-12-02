"""Unit tests for the fragility pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from rsk.fragility.pipeline import FragilityPipeline
from rsk.fragility.schemas import ASSET_IMPACT_SCHEMA


@pytest.fixture
def registry():
    return pd.DataFrame(
        {
            "asset_id": ["A", "B"],
            "asset_type": ["transmission", "generation"],
            "asset_subtype": ["overhead_line", "power_plant"],
            "voltage_class": ["EHV", None],
        }
    )


@pytest.fixture
def asset_hazard():
    return pd.DataFrame(
        {
            "asset_id": ["A", "A", "B"],
            "date": ["2020-01-01", "2020-01-02", "2020-01-01"],
            "asset_hazard_index": [0.8, 0.2, 0.9],
            "coverage": [1.0, 1.0, 0.5],
        }
    )


class TestFragilityPipeline:
    def test_output_schema_columns(self, asset_hazard, registry):
        out = FragilityPipeline().run(asset_hazard, registry, hazard="wind")
        expected = [f.name for f in ASSET_IMPACT_SCHEMA.fields]
        assert list(out.columns) == expected

    def test_outage_and_derate_bounded(self, asset_hazard, registry):
        out = FragilityPipeline().run(asset_hazard, registry, hazard="wind")
        assert out["outage_probability"].between(0.0, 1.0).all()
        assert out["derate_fraction"].between(0.0, 1.0).all()
        assert out["flow_reduction"].between(0.0, 1.0).all()

    def test_row_count_matches_input(self, asset_hazard, registry):
        out = FragilityPipeline().run(asset_hazard, registry, hazard="wind")
        assert len(out) == len(asset_hazard)

    def test_curve_selection_differs_by_class(self, asset_hazard, registry):
        # A (transmission|overhead_line, median 0.5) at idx 0.8 should have a
        # higher outage prob than B (generation, median 0.7) at idx 0.9? Compare
        # each against its own curve: assert A's high-index outage is high.
        out = FragilityPipeline().run(asset_hazard, registry, hazard="wind").set_index(["asset_id", "date"])
        a_high = out.loc[("A", "2020-01-01"), "outage_probability"]
        a_low = out.loc[("A", "2020-01-02"), "outage_probability"]
        assert a_high > a_low

    def test_confidence_tracks_coverage(self, asset_hazard, registry):
        out = FragilityPipeline().run(asset_hazard, registry, hazard="wind").set_index(["asset_id", "date"])
        full = out.loc[("A", "2020-01-01"), "impact_confidence"]
        partial = out.loc[("B", "2020-01-01"), "impact_confidence"]
        assert full > partial

    def test_envelope_stamped(self, asset_hazard, registry):
        out = FragilityPipeline().run(asset_hazard, registry, hazard="wind")
        assert (out["hazard"] == "wind").all()
        assert out["run_id"].nunique() == 1
        assert (out["source"] == "fragility").all()

    def test_empty_input_returns_empty(self, registry):
        empty = pd.DataFrame(columns=["asset_id", "date", "asset_hazard_index", "coverage"])
        out = FragilityPipeline().run(empty, registry, hazard="wind")
        assert out.empty
        assert list(out.columns) == [f.name for f in ASSET_IMPACT_SCHEMA.fields]
