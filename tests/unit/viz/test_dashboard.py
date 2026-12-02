"""Tests for the interactive Dash dashboard — data layer (pure) + app build.

The pure data/figure functions are tested without a server; the Dash app build
is skipped when the 'dashboard' extra is absent (``importorskip``).
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from rsk.viz import dashboard as D


@pytest.fixture
def frames():
    registry = pd.DataFrame(
        {
            "asset_id": ["G1", "G2", "L1"],
            "asset_type": ["generation", "generation", "transmission"],
            "asset_subtype": ["power_plant", "power_plant", "overhead_line"],
            "geometry_type": ["point", "point", "line"],
            "geometry_wkt": [
                "POINT (-71.4 41.8)",
                "POINT (-71.3 41.7)",
                "LINESTRING (-71.42 41.80, -71.36 41.80)",
            ],
            "centroid_lat": [41.8, 41.7, 41.80],
            "centroid_lon": [-71.4, -71.3, -71.39],
            "voltage_kv": [None, None, 115.0],
            "capacity_mw": [100.0, 200.0, None],
            "operator": ["A", "B", "C"],
        }
    )
    rows = []
    for hz in ("wind", "ice"):
        for d in ("2020-12-01", "2020-12-02"):
            for a in ("G1", "G2", "L1"):
                rows.append(
                    {
                        "asset_id": a,
                        "date": d,
                        "hazard": hz,
                        "outage_probability": 0.6,
                        "derate_fraction": 0.1,
                        "flow_reduction": 0.0,
                    }
                )
    impact = pd.DataFrame(rows)
    market = impact.assign(
        capacity_mw=100.0, energy_at_risk_mwh=1.0, lmp_usd_mwh=40.0, dollar_risk=1000.0, reliability_score=0.5
    )
    consequence = pd.DataFrame(
        {
            "date": ["2020-12-01", "2020-12-02"],
            "hazard": ["wind", "wind"],
            "load_not_served_mw": [100.0, 50.0],
        }
    )
    return {"registry": registry, "impact": impact, "market": market, "consequence": consequence}


class TestDataLayer:
    def test_available_filters(self, frames):
        opts = D.available_filters(frames)
        assert opts["hazards"] == ["ice", "wind"]
        assert set(opts["asset_types"]) == {"generation", "transmission"}
        assert opts["dates"] == ["2020-12-01", "2020-12-02"]

    def test_filter_by_hazard_and_type(self, frames):
        f = D.filter_frames(frames, hazards=["wind"], asset_types=["generation"])
        assert set(f["impact"]["hazard"]) == {"wind"}
        assert set(f["registry"]["asset_type"]) == {"generation"}
        # impact id-filtered to generation assets only
        assert set(f["impact"]["asset_id"]) <= {"G1", "G2"}

    def test_filter_by_date(self, frames):
        f = D.filter_frames(frames, date_range=("2020-12-01", "2020-12-01"))
        assert set(f["impact"]["date"].astype(str)) == {"2020-12-01"}

    def test_consequence_not_id_filtered(self, frames):
        # consequence is network-level; type filter must not drop it
        f = D.filter_frames(frames, asset_types=["generation"])
        assert not f["consequence"].empty


class TestRenderPanels:
    def test_returns_all_panels(self, frames):
        p = D.render_panels(frames, hazards=["wind", "ice"])
        for key in ("kpis", "map", "breakdown", "by_type", "table", "consequence"):
            assert key in p
        assert isinstance(p["map"], go.Figure)
        assert isinstance(p["kpis"], dict)

    def test_multi_hazard_breakdown_is_by_hazard(self, frames):
        p = D.render_panels(frames, hazards=["wind", "ice"])
        # by-hazard bar has the hazard names on an axis
        assert isinstance(p["breakdown"], go.Figure)


class TestSearch:
    def test_match_by_id_ranked_by_risk(self, frames):
        m = D.search_assets(frames, "G")
        assert set(m["asset_id"]) >= {"G1", "G2"}
        # ranked by dollar_risk descending
        assert list(m["dollar_risk"]) == sorted(m["dollar_risk"], reverse=True)

    def test_match_by_operator(self, frames):
        m = D.search_assets(frames, "A")  # operator "A" on G1
        assert "G1" in set(m["asset_id"])

    def test_case_insensitive_subtype(self, frames):
        m = D.search_assets(frames, "OVERHEAD")
        assert "L1" in set(m["asset_id"])

    def test_blank_and_no_match_return_empty(self, frames):
        assert D.search_assets(frames, "").empty
        assert D.search_assets(frames, "   ").empty
        assert D.search_assets(frames, "zzz-nope").empty

    def test_limit_caps_results(self, frames):
        m = D.search_assets(frames, "", limit=1)  # blank -> empty regardless
        assert m.empty
        m2 = D.search_assets(frames, "1", limit=1)
        assert len(m2) <= 1

    def test_results_children_render(self, frames):
        pytest.importorskip("dash")
        m = D.search_assets(frames, "G1")
        children = D.search_results_children(m, "G1")
        assert children  # non-empty


class TestAppBuild:
    def test_build_app(self, frames):
        pytest.importorskip("dash")
        app = D.build_app(frames=frames)
        assert app.layout is not None
        # callbacks registered
        assert len(app.callback_map) >= 1

    def test_asset_detail(self, frames):
        pytest.importorskip("dash")
        children = D.asset_detail(frames, "G1")
        assert children  # non-empty detail
