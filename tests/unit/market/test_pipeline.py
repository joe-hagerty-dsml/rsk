"""Unit tests for the market exposure pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from rsk.market.lmp import FrameLMPProvider
from rsk.market.pipeline import MarketExposurePipeline
from rsk.market.schemas import ECONOMIC_EXPOSURE_SCHEMA


@pytest.fixture
def registry():
    return pd.DataFrame(
        {
            "asset_id": ["G1", "G2", "L1"],
            "capacity_mw": [100.0, 200.0, None],
        }
    )


@pytest.fixture
def impact():
    return pd.DataFrame(
        {
            "asset_id": ["G1", "G2", "L1"],
            "date": ["2020-01-01"] * 3,
            "hazard": ["wind"] * 3,
            "outage_probability": [0.5, 0.0, 0.2],
            "derate_fraction": [0.0, 0.5, 0.0],
            "flow_reduction": [0.0] * 3,
        }
    )


class TestMarketPipeline:
    def test_schema_columns(self, impact, registry):
        out = MarketExposurePipeline().run(impact, registry)
        assert list(out.columns) == [f.name for f in ECONOMIC_EXPOSURE_SCHEMA.fields]

    def test_dollar_risk_math(self, impact, registry):
        out = MarketExposurePipeline().run(impact, registry).set_index("asset_id")
        # G1: 100*0.5*24=1200 MWh * $40 = 48000
        assert out.loc["G1", "dollar_risk"] == pytest.approx(48000.0)
        # G2: 200*0.5*24=2400 * 40 = 96000
        assert out.loc["G2", "dollar_risk"] == pytest.approx(96000.0)

    def test_capacityless_asset_zero_dollar_but_has_reliability(self, impact, registry):
        out = MarketExposurePipeline().run(impact, registry).set_index("asset_id")
        assert out.loc["L1", "dollar_risk"] == 0.0
        assert out.loc["L1", "reliability_score"] == pytest.approx(0.14)

    def test_lmp_provider_overrides_price(self, impact, registry):
        lmp = pd.DataFrame({"date": ["2020-01-01"], "lmp_usd_mwh": [100.0]})
        out = (
            MarketExposurePipeline()
            .run(
                impact,
                registry,
                lmp_provider=FrameLMPProvider(lmp),
            )
            .set_index("asset_id")
        )
        assert out.loc["G1", "dollar_risk"] == pytest.approx(120000.0)

    def test_envelope_stamped(self, impact, registry):
        out = MarketExposurePipeline().run(impact, registry)
        assert (out["source"] == "market").all()
        assert out["run_id"].nunique() == 1
        assert (out["hazard"] == "wind").all()

    def test_empty_returns_empty(self, registry):
        empty = pd.DataFrame(columns=["asset_id", "date", "hazard", "outage_probability", "derate_fraction"])
        out = MarketExposurePipeline().run(empty, registry)
        assert out.empty
        assert list(out.columns) == [f.name for f in ECONOMIC_EXPOSURE_SCHEMA.fields]
