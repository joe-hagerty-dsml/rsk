"""Unit tests for the SimAdapter contract via MockSimAdapter (no real sim).

This validates the entire base orchestration — build -> per-day apply/solve/
consequence -> envelope finalize — with zero optional dependencies installed.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rsk.adapters import MockFederate, MockSimAdapter
from rsk.adapters.schemas import NETWORK_CONSEQUENCE_SCHEMA


@pytest.fixture
def registry():
    return pd.DataFrame(
        {
            "asset_id": ["G1", "G2", "L1"],
            "domain": ["power", "power", "power"],
            "asset_type": ["generation", "generation", "transmission"],
            "asset_subtype": ["power_plant", "power_plant", "overhead_line"],
            "geometry_type": ["point", "point", "line"],
            "capacity_mw": [100.0, 200.0, None],
        }
    )


@pytest.fixture
def impact():
    return pd.DataFrame(
        {
            "asset_id": ["G1", "G2", "L1", "G1", "G2", "L1"],
            "date": ["2020-01-01"] * 3 + ["2020-01-02"] * 3,
            "hazard": ["wind"] * 6,
            "outage_probability": [0.1, 0.95, 0.0, 0.0, 0.0, 0.0],
            "derate_fraction": [0.2, 0.0, 0.5, 0.0, 0.0, 0.0],
            "flow_reduction": [0.0] * 6,
        }
    )


class TestMockAdapterContract:
    def test_output_schema(self, registry, impact):
        out = MockSimAdapter().run(registry, impact)
        assert list(out.columns) == [f.name for f in NETWORK_CONSEQUENCE_SCHEMA.fields]

    def test_one_row_per_date(self, registry, impact):
        out = MockSimAdapter().run(registry, impact)
        assert len(out) == 2

    def test_capacity_accounting(self, registry, impact):
        out = MockSimAdapter().run(registry, impact).set_index("date")
        # day1: G1 100*0.9*0.8=72 + G2 200*0.05=10 -> 82 ; demand 0.6*300=180
        assert out.loc["2020-01-01", "available_capacity_mw"] == pytest.approx(82.0)
        assert out.loc["2020-01-01", "demand_mw"] == pytest.approx(180.0)
        assert out.loc["2020-01-01", "load_not_served_mw"] == pytest.approx(98.0)
        # day2: full availability
        assert out.loc["2020-01-02", "available_capacity_mw"] == pytest.approx(300.0)
        assert out.loc["2020-01-02", "load_not_served_mw"] == pytest.approx(0.0)

    def test_envelope_and_hazard_stamped(self, registry, impact):
        out = MockSimAdapter().run(registry, impact)
        assert (out["hazard"] == "wind").all()
        assert (out["solver"] == "mock").all()
        assert (out["domain"] == "power").all()
        assert out["network_confidence"].notna().all()
        assert out["run_id"].nunique() == 1

    def test_hazard_override(self, registry, impact):
        out = MockSimAdapter().run(registry, impact, hazard="ice")
        assert (out["hazard"] == "ice").all()

    def test_empty_impact_returns_empty(self, registry):
        empty = pd.DataFrame(
            columns=["asset_id", "date", "hazard", "outage_probability", "derate_fraction", "flow_reduction"]
        )
        out = MockSimAdapter().run(registry, empty)
        assert out.empty
        assert list(out.columns) == [f.name for f in NETWORK_CONSEQUENCE_SCHEMA.fields]

    def test_mock_federate_alias(self):
        assert MockFederate is MockSimAdapter
