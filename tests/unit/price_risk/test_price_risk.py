"""Unit tests for the price-risk engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsk.price_risk import PriceRiskConfig, PriceRiskPipeline
from rsk.price_risk import kernels
from rsk.price_risk.schemas import ASSET_REVENUE_RISK_SCHEMA


class TestKernels:
    def test_lmp_mean_preserved(self):
        rng = np.random.default_rng(0)
        lmp = kernels.simulate_lmp(40.0, 0.4, 100_000, rng)
        assert lmp.mean() == pytest.approx(40.0, rel=0.03)

    def test_revenue_at_risk_positive(self):
        rng = np.random.default_rng(1)
        lmp = kernels.simulate_lmp(40.0, 0.5, 20_000, rng)
        rev = kernels.annual_revenue(100.0, 0.5, 8760, lmp)
        exp, down, rar = kernels.revenue_at_risk(rev, 0.05)
        assert exp > down                # downside below expected
        assert rar == pytest.approx(exp - down)


@pytest.fixture
def registry():
    return pd.DataFrame({
        "asset_id": ["G1", "G2", "L1"],
        "asset_type": ["generation", "generation", "transmission"],
        "capacity_mw": [100.0, 200.0, None],
    })


class TestPriceRiskPipeline:
    def test_schema_and_generation_only(self, registry):
        out = PriceRiskPipeline().run(registry)
        assert list(out.columns) == [f.name for f in ASSET_REVENUE_RISK_SCHEMA.fields]
        assert set(out["asset_id"]) == {"G1", "G2"}   # transmission excluded

    def test_revenue_scales_with_capacity(self, registry):
        out = PriceRiskPipeline().run(registry).set_index("asset_id")
        assert out.loc["G2", "expected_revenue_usd"] == pytest.approx(
            2 * out.loc["G1", "expected_revenue_usd"], rel=1e-6)

    def test_higher_volatility_more_risk(self, registry):
        lo = PriceRiskPipeline(PriceRiskConfig(lmp_log_sigma=0.2)).run(registry)
        hi = PriceRiskPipeline(PriceRiskConfig(lmp_log_sigma=0.8)).run(registry)
        assert hi["revenue_at_risk_usd"].sum() > lo["revenue_at_risk_usd"].sum()

    def test_no_generation_returns_empty(self):
        reg = pd.DataFrame({"asset_id": ["L1"], "asset_type": ["transmission"],
                            "capacity_mw": [None]})
        assert PriceRiskPipeline().run(reg).empty
