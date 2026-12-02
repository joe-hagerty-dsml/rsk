"""Unit tests for the sim-agnostic AssetNetwork builder."""

from __future__ import annotations

import pandas as pd

from rsk.adapters._base.network import (
    DEFAULT_GEN_MW,
    build_asset_network,
)


def _registry():
    return pd.DataFrame(
        {
            "asset_id": ["G1", "G2", "L1", "S1", "X1"],
            "domain": ["power", "power", "power", "power", "gas"],
            "asset_type": ["generation", "generation", "transmission", "transmission", "transmission"],
            "asset_subtype": [
                "power_plant",
                "power_plant",
                "overhead_line",
                "substation",
                "pipeline_segment",
            ],
            "geometry_type": ["point", "point", "line", "point", "line"],
            "capacity_mw": [100.0, None, None, None, None],
        }
    )


class TestBuildAssetNetwork:
    def test_selects_power_domain(self):
        net = build_asset_network(_registry(), domain="power")
        # gas asset X1 excluded
        assert set(net.generators["asset_id"]) == {"G1", "G2"}

    def test_fills_missing_capacity(self):
        net = build_asset_network(_registry())
        caps = net.generators.set_index("asset_id")["capacity_mw"]
        assert caps["G1"] == 100.0
        assert caps["G2"] == DEFAULT_GEN_MW

    def test_demand_is_load_factor_times_capacity(self):
        net = build_asset_network(_registry(), load_factor=0.5)
        assert net.demand_mw == 0.5 * (100.0 + DEFAULT_GEN_MW)

    def test_counts_substations_and_lines(self):
        net = build_asset_network(_registry())
        assert net.n_substations == 1
        assert set(net.lines["asset_id"]) == {"L1"}  # only power-domain line

    def test_synthetic_confidence_is_low(self):
        net = build_asset_network(_registry())
        assert 0.0 < net.confidence < 0.5

    def test_total_capacity_property(self):
        net = build_asset_network(_registry())
        assert net.total_capacity_mw == 100.0 + DEFAULT_GEN_MW
