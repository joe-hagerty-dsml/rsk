"""Integration test for the state_runner L4 chain (assets -> ... -> dashboard).

Exercises the exact container code path the Dockerized RI run uses for the
energy-asset layers — registry build, fragility impact, sim consequence, market
exposure, and the exposure dashboard — fully offline (no gridMET / network) by
staging a small GPPD fixture in the cache and synthesizing a gold hazard table.
"""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.orchestration.state_bbox import bbox_for_state
from hazard_platform.sources.cache import SourceCache
from rsk.orchestration import runner as state_runner

pytestmark = pytest.mark.integration


@pytest.fixture
def cache(tmp_path):
    """Cache with a GPPD fixture of a few RI-located power plants."""
    root = tmp_path / "cache"
    (root / "wri_gppd").mkdir(parents=True)
    gppd = pd.DataFrame(
        {
            "gppd_idnr": ["RI1", "RI2", "RI3"],
            "name": ["Manchester St", "Tiverton", "Ocean State"],
            "capacity_mw": [150.0, 265.0, 560.0],
            "latitude": [41.82, 41.63, 41.70],
            "longitude": [-71.40, -71.20, -71.50],
            "primary_fuel": ["Gas", "Gas", "Gas"],
            "owner": ["Util A", "Util B", "Util C"],
        }
    )
    gppd.to_csv(root / "wri_gppd" / "global_power_plant_database.csv", index=False)
    return SourceCache(root=root)


def test_state_runner_l4_chain(cache, tmp_path):
    state = bbox_for_state("RI")
    out = tmp_path / "out" / "RI"
    out.mkdir(parents=True)

    # 1) Asset registry from the staged GPPD fixture. download=False keeps the
    #    test hermetic (no live HIFLD/GPPD fetch); the staged CSV is used.
    registry, xref = state_runner._build_asset_registry(
        state,
        h3_resolution=9,
        cache=cache,
        out_dir=out,
        download=False,
    )
    assert len(registry) == 3  # three RI plants snapped
    assert (out / "assets" / "asset_registry.parquet").exists()
    assert not xref.empty

    # 2) Synthesize a gold wind hazard over the cells the assets occupy.
    cells = sorted(xref["h3_index_res9"].unique())
    gold = pd.DataFrame(
        [{"h3_index_res9": c, "date": "2020-01-01", "hazard_index": 0.8} for c in cells]
        + [{"h3_index_res9": c, "date": "2020-01-02", "hazard_index": 0.3} for c in cells]
    )
    golds = {"wind": gold}

    # 3) Fragility impact, sim consequence (mock), market exposure.
    impacts = state_runner._decorate_with_impact(golds, registry, xref, out)
    assert "wind" in impacts and not impacts["wind"].empty
    assert (out / "impact" / "wind.parquet").exists()

    state_runner._decorate_with_consequence(impacts, registry, out, adapter="mock")
    assert (out / "consequence" / "wind.parquet").exists()

    state_runner._decorate_with_market(impacts, registry, out)
    assert (out / "market" / "wind.parquet").exists()

    # 4) Exposure dashboard from the written parquet.
    state_runner._render_exposure_dashboard(out)
    report = out / "assets" / "exposure.html"
    assert report.exists()
    html = report.read_text()
    assert "<div" in html and "plotly" in html.lower()

    # The market exposure should carry real dollar-risk for these plants.
    exposure = pd.read_parquet(out / "market" / "wind.parquet")
    assert exposure["dollar_risk"].sum() > 0
