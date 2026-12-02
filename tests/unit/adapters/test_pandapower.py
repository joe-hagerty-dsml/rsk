"""Tests for the pandapower adapter — skipped without the sim-power extra.

These carry the ``sim`` marker and ``importorskip`` so CI without the optional
extra skips them cleanly, while a sim-power environment exercises a real AC
power flow.
"""

from __future__ import annotations

import pandas as pd
import pytest

pytestmark = pytest.mark.sim

pp = pytest.importorskip("pandapower")

from rsk.adapters.power.pandapower import (  # noqa: E402
    PandapowerAdapter,
    pandapower_available,
)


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


def test_pandapower_available():
    assert pandapower_available() is True


def test_power_flow_converges_and_reports(registry, impact):
    out = PandapowerAdapter().run(registry, impact)
    assert len(out) == 2
    assert out["converged"].all()
    # line loading is populated on convergence
    assert out["max_line_loading_pct"].notna().all()
    # day2 has full generation availability
    day2 = out.set_index("date").loc["2020-01-02"]
    assert day2["available_capacity_mw"] == pytest.approx(300.0)
    assert day2["load_not_served_mw"] == pytest.approx(0.0)


def test_full_outage_knocks_out_generator(registry, impact):
    # G2 has outage 0.95 on day1 -> out of service
    out = PandapowerAdapter().run(registry, impact).set_index("date")
    assert out.loc["2020-01-01", "n_outaged"] >= 1.0
    assert out.loc["2020-01-01", "available_capacity_mw"] < 300.0
