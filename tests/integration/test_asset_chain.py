"""Integration test: asset registry -> grid snap -> inherit gold hazard.

Exercises the full Phase-1 chain offline (no gridMET / Spark): build a
registry from fixtures, then join a synthetic gold hazard table onto the
assets and assert every asset inherits a hazard index.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sources.cache import SourceCache
from rsk.assets.config import AssetRegistryConfig
from rsk.assets.pipeline import AssetRegistryPipeline
from rsk.assets.registry import inherit_hazard

pytestmark = pytest.mark.integration


@dataclass
class BBox:
    code: str
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float


RI = BBox("RI", -71.907, 41.095, -71.120, 42.019)


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / "cache"
    (root / "hifld").mkdir(parents=True)
    subs = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"ID": "s1", "MAX_VOLT": 345},
                "geometry": {"type": "Point", "coordinates": [-71.40, 41.80]},
            },
            {
                "type": "Feature",
                "properties": {"ID": "l1", "VOLTAGE": 230},
                "geometry": {"type": "LineString", "coordinates": [[-71.42, 41.80], [-71.36, 41.80]]},
            },
        ],
    }
    # one point + one line layer
    (root / "hifld" / "substations.geojson").write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": subs["features"][:1],
            }
        )
    )
    (root / "hifld" / "transmission_lines.geojson").write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": subs["features"][1:],
            }
        )
    )
    return SourceCache(root=root)


def test_assets_inherit_hazard_index(cache):
    config = AssetRegistryConfig(h3_resolution=9)
    tables = AssetRegistryPipeline(config).run(bbox=RI, cache=cache)
    registry, xref = tables["asset_registry"], tables["asset_h3_xref"]
    assert len(registry) == 2
    assert not xref.empty

    # Build a synthetic gold hazard table covering every cell the assets touch.
    cells = sorted(xref["h3_index_res9"].unique())
    dates = pd.to_datetime(["2020-01-01", "2020-01-02"]).date
    rows = []
    for d_i, date in enumerate(dates):
        for c_i, cell in enumerate(cells):
            rows.append(
                {
                    "h3_index_res9": cell,
                    "date": date,
                    "hazard_index": 0.1 * (c_i % 5) + 0.05 * d_i,
                }
            )
    gold = pd.DataFrame(rows)

    asset_hazard = inherit_hazard(gold, xref, hazard_col="hazard_index")

    # Every asset gets a row for every date, with a finite inherited index.
    assert set(asset_hazard["asset_id"]) == set(registry["asset_id"])
    assert len(asset_hazard) == len(registry) * len(dates)
    assert asset_hazard["asset_hazard_index"].notna().all()
    assert np.allclose(asset_hazard["coverage"].to_numpy(), 1.0)


def test_full_chain_registry_inherit_fragility(cache):
    """assets -> inherit_hazard -> fragility produces bounded asset impact."""
    from rsk.fragility.pipeline import FragilityPipeline

    tables = AssetRegistryPipeline(AssetRegistryConfig(h3_resolution=9)).run(
        bbox=RI,
        cache=cache,
    )
    registry, xref = tables["asset_registry"], tables["asset_h3_xref"]

    cells = sorted(xref["h3_index_res9"].unique())
    dates = pd.to_datetime(["2020-01-01", "2020-01-02"]).date
    gold = pd.DataFrame(
        [
            {"h3_index_res9": cell, "date": date, "hazard_index": 0.7 + 0.05 * d_i}
            for d_i, date in enumerate(dates)
            for cell in cells
        ]
    )

    asset_hazard = inherit_hazard(
        gold,
        xref,
        hazard_col="hazard_index",
        out_col="asset_hazard_index",
    )
    impact = FragilityPipeline().run(asset_hazard, registry, hazard="wind")

    assert set(impact["asset_id"]) == set(registry["asset_id"])
    assert impact["outage_probability"].between(0.0, 1.0).all()
    assert impact["derate_fraction"].between(0.0, 1.0).all()
    assert (impact["hazard"] == "wind").all()
    # High hazard index (0.7+) should drive a non-trivial outage probability.
    assert impact["outage_probability"].max() > 0.3
