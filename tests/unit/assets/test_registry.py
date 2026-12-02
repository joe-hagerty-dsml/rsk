"""Unit tests for inherit_hazard — the weighted asset<->hazard join."""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import pytest

from rsk.assets.registry import inherit_hazard


@pytest.fixture
def toy():
    c1 = h3.latlng_to_cell(41.80, -71.40, 9)
    c2 = h3.latlng_to_cell(41.80, -71.39, 9)
    xref = pd.DataFrame(
        {
            "asset_id": ["A", "A"],
            "h3_index_res9": [c1, c2],
            "weight": [0.25, 0.75],
        }
    )
    gold = pd.DataFrame(
        {
            "h3_index_res9": [c1, c2, c1, c2],
            "date": ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"],
            "hazard_index": [0.0, 1.0, 0.4, 0.8],
        }
    )
    return c1, c2, xref, gold


class TestInheritHazard:
    def test_weighted_mean_per_day(self, toy):
        _, _, xref, gold = toy
        out = inherit_hazard(gold, xref, hazard_col="hazard_index")
        out = out.set_index("date")
        assert out.loc["2020-01-01", "asset_hazard_index"] == pytest.approx(0.75)
        assert out.loc["2020-01-02", "asset_hazard_index"] == pytest.approx(0.70)

    def test_full_coverage(self, toy):
        _, _, xref, gold = toy
        out = inherit_hazard(gold, xref, hazard_col="hazard_index")
        assert np.allclose(out["coverage"].to_numpy(), 1.0)
        assert (out["n_cells"] == 2).all()

    def test_partial_coverage_renormalizes(self, toy):
        c1, _, xref, gold = toy
        gold_partial = gold[gold["h3_index_res9"] == c1]
        out = inherit_hazard(gold_partial, xref, hazard_col="hazard_index")
        # only c1 (weight 0.25) is present -> coverage 0.25, value == c1 value
        assert out["coverage"].iloc[0] == pytest.approx(0.25)
        out = out.set_index("date")
        assert out.loc["2020-01-01", "asset_hazard_index"] == pytest.approx(0.0)
        assert out.loc["2020-01-02", "asset_hazard_index"] == pytest.approx(0.4)

    def test_custom_out_col(self, toy):
        _, _, xref, gold = toy
        out = inherit_hazard(
            gold,
            xref,
            hazard_col="hazard_index",
            out_col="wind_on_asset",
        )
        assert "wind_on_asset" in out.columns

    def test_missing_columns_raises(self, toy):
        _, _, xref, gold = toy
        with pytest.raises(KeyError):
            inherit_hazard(gold.drop(columns=["hazard_index"]), xref, hazard_col="hazard_index")

    def test_no_overlap_returns_empty(self, toy):
        _, _, xref, gold = toy
        gold_elsewhere = gold.copy()
        gold_elsewhere["h3_index_res9"] = h3.latlng_to_cell(0.0, 0.0, 9)
        out = inherit_hazard(gold_elsewhere, xref, hazard_col="hazard_index")
        assert out.empty
        assert "asset_hazard_index" in out.columns
