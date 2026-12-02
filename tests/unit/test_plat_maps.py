"""Geographic risk views. Asserted on the emitted document, no browser needed."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plat")

from rsk.viz.plat_maps import contribution_map, hazard_exposure_map  # noqa: E402


def registry(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "asset_id": [f"a{i}" for i in range(n)],
            "latitude": 41.8 + rng.normal(0, 0.05, n),
            "longitude": -71.4 + rng.normal(0, 0.05, n),
        }
    )


def contributions(n=40, seed=1):
    return np.random.default_rng(seed).exponential(2e6, n)


def test_contribution_map_colors_and_sizes_by_value():
    reg, contrib = registry(), contributions()
    m = contribution_map(reg, contrib, alpha=0.99)
    layer = m.layers[0]
    assert layer.colors() is not None, "contributions must reach the color scale"
    radii = layer.radii()
    assert radii.max() > radii.min(), "area must carry magnitude"


def test_top_n_reports_the_share_it_kept():
    reg, contrib = registry(), contributions()
    m = contribution_map(reg, contrib, top_n=10)
    assert "10 assets" in m.subtitle and "% of total)" in m.subtitle
    assert len(m.layers[0].frame) == 10


def test_misaligned_contributions_are_refused():
    reg, contrib = registry(), contributions()
    with pytest.raises(ValueError, match="pass asset_ids"):
        contribution_map(reg, contrib[:5])


def test_asset_ids_align_explicitly_and_subset():
    reg, contrib = registry(), contributions()
    ids = reg["asset_id"].to_numpy()[::-1]  # deliberately reversed
    m = contribution_map(reg, contrib[::-1], asset_ids=ids)
    assert len(m.layers[0].frame) == len(reg)


def test_missing_coordinate_columns_are_named():
    reg = registry().drop(columns=["latitude"])
    with pytest.raises(KeyError, match="latitude"):
        contribution_map(reg, contributions())


def test_hazard_exposure_map_draws_both_layers():
    h3 = pytest.importorskip("h3")
    reg = registry()
    cells = list(h3.grid_disk(h3.latlng_to_cell(41.8, -71.4, 9), 8))
    hazard = pd.DataFrame(
        {
            "h3_index_res9": cells,
            "hazard_index": np.random.default_rng(2).random(len(cells)),
        }
    )
    m = hazard_exposure_map(hazard, reg, contributions=contributions())
    names = [layer["name"] for layer in m.summary()["layers"]]
    assert names == ["Hazard Index", "Tail contribution"]
    assert m.to_html().count("L.polygon") == 0


def test_hazard_frame_columns_are_checked():
    reg = registry()
    with pytest.raises(KeyError, match="h3_index_res9"):
        hazard_exposure_map(pd.DataFrame({"x": [1]}), reg)
