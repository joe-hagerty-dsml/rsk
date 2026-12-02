"""Smoke + behaviour tests for the L4 exposure viz module.

Mirrors ``test_interactive``: every function returns a Plotly Figure with at
least one trace, the HTML report carries the structural markers downstream
consumers depend on, and empty inputs degrade to a valid (empty) figure.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from rsk.viz import exposure


@pytest.fixture
def registry():
    return pd.DataFrame(
        {
            "asset_id": ["G1", "G2", "L1"],
            "asset_type": ["generation", "generation", "transmission"],
            "asset_subtype": ["power_plant", "power_plant", "overhead_line"],
            "voltage_class": [None, None, "EHV"],
            "centroid_lat": [41.8, 41.7, 41.75],
            "centroid_lon": [-71.4, -71.3, -71.35],
        }
    )


@pytest.fixture
def impact():
    return pd.DataFrame(
        {
            "asset_id": ["G1", "G2", "L1", "G1"],
            "date": ["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-02"],
            "hazard": ["wind"] * 4,
            "outage_probability": [0.8, 0.2, 0.5, 0.3],
            "derate_fraction": [0.4, 0.0, 0.6, 0.1],
        }
    )


@pytest.fixture
def exposure_df():
    return pd.DataFrame({"asset_id": ["G1", "G2"], "dollar_risk": [48000.0, 96000.0]})


@pytest.fixture
def consequence():
    return pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-02"],
            "hazard": ["wind", "wind"],
            "load_not_served_mw": [98.0, 0.0],
        }
    )


class TestFiguresReturnPlotly:
    def test_asset_impact_map_with_metric(self, registry, impact):
        fig = exposure.asset_impact_map(registry, impact)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1

    def test_asset_impact_map_without_impact(self, registry):
        fig = exposure.asset_impact_map(registry, None)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1  # colored by asset_type

    def test_dollar_risk_ranking(self, exposure_df):
        fig = exposure.dollar_risk_ranking(exposure_df, top_n=10)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1

    def test_consequence_time_series(self, consequence):
        fig = exposure.consequence_time_series(consequence)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1


class TestEmptyResilience:
    def test_empty_ranking(self):
        fig = exposure.dollar_risk_ranking(pd.DataFrame(columns=["asset_id", "dollar_risk"]))
        assert isinstance(fig, go.Figure)

    def test_missing_metric_consequence(self, consequence):
        fig = exposure.consequence_time_series(consequence, metric="not_a_column")
        assert isinstance(fig, go.Figure)


class TestInfrastructureMap:
    @pytest.fixture
    def geo_registry(self):
        return pd.DataFrame(
            {
                "asset_id": ["L1", "G1"],
                "asset_type": ["transmission", "generation"],
                "asset_subtype": ["overhead_line", "power_plant"],
                "geometry_type": ["line", "point"],
                "geometry_wkt": ["LINESTRING (-71.42 41.80, -71.36 41.80)", "POINT (-71.40 41.70)"],
                "centroid_lat": [41.80, 41.70],
                "centroid_lon": [-71.39, -71.40],
                "capacity_mw": [None, 120.0],
            }
        )

    def test_lines_and_markers_present(self, geo_registry):
        fig = exposure.infrastructure_map(geo_registry)
        modes = {t.mode for t in fig.data}
        assert "lines" in modes  # transmission line traces
        assert "markers" in modes  # generation markers
        assert "Generation" in [t.name for t in fig.data]

    def test_lines_colored_by_exposure_bins(self, geo_registry):
        # 4 exposure-bin line traces exist (named by band).
        fig = exposure.infrastructure_map(geo_registry)
        assert {"0–25%", "25–50%", "50–75%", "75–100%"} <= {t.name for t in fig.data}

    def test_highlight_adds_match_trace_and_recenters(self, geo_registry):
        fig = exposure.infrastructure_map(geo_registry, highlight_ids={"G1"})
        assert "🔍 search match" in [t.name for t in fig.data]
        # recenters onto the matched asset (G1 at -71.40, 41.70)
        assert fig.layout.map.center.lat == pytest.approx(41.70, abs=1e-6)
        assert fig.layout.map.zoom == 11  # single match -> close zoom

    def test_no_highlight_when_ids_none(self, geo_registry):
        fig = exposure.infrastructure_map(geo_registry)
        assert "🔍 search match" not in [t.name for t in fig.data]

    def test_hazard_selector_dropdown(self):
        reg = pd.DataFrame(
            {
                "asset_id": ["G1"],
                "asset_type": ["generation"],
                "asset_subtype": ["power_plant"],
                "geometry_type": ["point"],
                "geometry_wkt": ["POINT (-71.4 41.7)"],
                "centroid_lat": [41.7],
                "centroid_lon": [-71.4],
                "capacity_mw": [100.0],
            }
        )
        imp = pd.DataFrame(
            {
                "asset_id": ["G1", "G1"],
                "date": ["d1", "d1"],
                "hazard": ["wind", "ice"],
                "outage_probability": [0.8, 0.3],
                "derate_fraction": [0.0, 0.0],
            }
        )
        fig = exposure.infrastructure_map(reg, imp)
        # a dropdown with All/wind/ice buttons
        assert fig.layout.updatemenus
        labels = [b.label for b in fig.layout.updatemenus[0].buttons]
        assert "wind" in labels and "ice" in labels


class TestBreakdowns:
    @pytest.fixture
    def multi_exposure(self):
        return pd.DataFrame(
            {
                "asset_id": ["G1", "G2", "G1", "G2"],
                "hazard": ["wind", "wind", "ice", "ice"],
                "dollar_risk": [10.0, 20.0, 30.0, 40.0],
            }
        )

    def test_risk_by_hazard(self, multi_exposure):
        fig = exposure.risk_by_hazard(multi_exposure)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1

    def test_risk_by_type(self, multi_exposure, registry):
        fig = exposure.risk_by_type(multi_exposure, registry)
        assert isinstance(fig, go.Figure)

    def test_top_assets_table(self, multi_exposure, registry, impact):
        fig = exposure.top_assets_table(multi_exposure, registry, impact)
        assert isinstance(fig, go.Figure)
        assert any(isinstance(t, go.Table) for t in fig.data)


class TestKpis:
    def test_at_risk_uses_peak_not_mean(self):
        reg = pd.DataFrame(
            {"asset_id": ["A"], "asset_type": ["generation"], "asset_subtype": ["power_plant"]}
        )
        # mean outage 0.3 (< 0.5) but peak 0.9 (>= 0.5) -> counted at risk
        imp = pd.DataFrame(
            {
                "asset_id": ["A", "A"],
                "date": ["d1", "d2"],
                "hazard": ["wind", "wind"],
                "outage_probability": [0.9, 0.0],
                "derate_fraction": [0.0, 0.0],
            }
        )
        kpis = exposure.compute_kpis(reg, imp, outage_threshold=0.5)
        # the at-risk KPI key contains the threshold; its value should be "1"
        at_risk = [v for k, v in kpis.items() if "At risk" in k][0]
        assert at_risk == "1"


class TestHtmlReport:
    def test_report_has_structural_markers(
        self,
        registry,
        impact,
        exposure_df,
        consequence,
    ):
        html = exposure.exposure_report_html(
            registry,
            impact,
            exposure=exposure_df,
            consequence=consequence,
        )
        assert "<div" in html
        assert "plotly" in html.lower()
        assert "<h1>" in html

    def test_report_minimal_inputs(self, registry, impact):
        html = exposure.exposure_report_html(registry, impact)
        assert "<div" in html
