"""Unit tests for the analytic gas-flow adapter (no external simulator)."""

from __future__ import annotations

import pandas as pd
import pytest

from rsk.adapters import GasFlowAdapter
from rsk.adapters._base.network import (
    DEFAULT_GAS_MMCFD,
    build_asset_network,
)
from rsk.adapters.schemas import NETWORK_CONSEQUENCE_SCHEMA


@pytest.fixture
def gas_registry():
    return pd.DataFrame(
        {
            "asset_id": ["T1", "T2", "P1"],
            "domain": ["gas", "gas", "gas"],
            "asset_type": ["terminal", "lng", "transmission"],
            "asset_subtype": ["lng_terminal", "lng_terminal", "pipeline_segment"],
            "geometry_type": ["point", "point", "line"],
            "capacity_mmcfd": [100.0, 200.0, None],
        }
    )


@pytest.fixture
def gas_impact():
    return pd.DataFrame(
        {
            "asset_id": ["T1", "T2", "P1", "T1", "T2", "P1"],
            "date": ["2020-01-01"] * 3 + ["2020-01-02"] * 3,
            "hazard": ["ice"] * 6,
            "outage_probability": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            "derate_fraction": [0.0] * 6,
            "flow_reduction": [0.0, 0.0, 0.3, 0.0, 0.0, 0.0],
        }
    )


class TestGasNetworkBuild:
    def test_gas_supply_from_terminals_and_lng(self, gas_registry):
        net = build_asset_network(gas_registry, domain="gas")
        assert set(net.generators["asset_id"]) == {"T1", "T2"}
        assert net.meta["capacity_units"] == "mmcfd"

    def test_fills_missing_gas_capacity(self):
        reg = pd.DataFrame(
            {
                "asset_id": ["T1"],
                "domain": ["gas"],
                "asset_type": ["lng"],
                "asset_subtype": ["lng_terminal"],
                "geometry_type": ["point"],
            }
        )
        net = build_asset_network(reg, domain="gas")
        assert net.generators.iloc[0]["capacity_mw"] == DEFAULT_GAS_MMCFD


class TestGasFlowAdapter:
    def test_throughput_accounting(self, gas_registry, gas_impact):
        out = GasFlowAdapter().run(gas_registry, gas_impact).set_index("date")
        # day1: supply 100*0.5+200=250; pipe flow_reduction 0.3 -> 175;
        # demand 0.6*300=180 -> tns 5
        assert out.loc["2020-01-01", "available_throughput_mmcfd"] == pytest.approx(175.0)
        assert out.loc["2020-01-01", "demand_mmcfd"] == pytest.approx(180.0)
        assert out.loc["2020-01-01", "throughput_not_served_mmcfd"] == pytest.approx(5.0)
        # day2: full supply, no reduction -> no shortfall
        assert out.loc["2020-01-02", "throughput_not_served_mmcfd"] == pytest.approx(0.0)

    def test_domain_and_schema(self, gas_registry, gas_impact):
        out = GasFlowAdapter().run(gas_registry, gas_impact)
        assert (out["domain"] == "gas").all()
        assert (out["solver"] == "gas_analytic").all()
        assert list(out.columns) == [f.name for f in NETWORK_CONSEQUENCE_SCHEMA.fields]

    def test_power_fields_null_for_gas(self, gas_registry, gas_impact):
        out = GasFlowAdapter().run(gas_registry, gas_impact)
        assert out["available_capacity_mw"].isna().all()
        assert out["demand_mw"].isna().all()

    def test_pressure_ratio_bounded(self, gas_registry, gas_impact):
        out = GasFlowAdapter().run(gas_registry, gas_impact)
        assert out["min_pressure_ratio"].between(0.0, 1.0).all()
