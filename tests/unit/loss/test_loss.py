"""Unit tests for the loss engine (frequency, severity, Monte Carlo)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsk.loss import LossConfig, LossPipeline, kernels
from rsk.loss.schemas import ASSET_LOSS_SCHEMA, PORTFOLIO_LOSS_SCHEMA


class TestKernels:
    def test_annual_frequency_from_daily(self):
        lam = kernels.annual_event_frequency(np.array([0.1, 0.0]), days_per_year=365.0)
        assert lam[0] == pytest.approx(36.5)
        assert lam[1] == 0.0

    def test_frequency_capped(self):
        lam = kernels.annual_event_frequency(np.array([0.9]), cap=52.0)
        assert lam[0] == 52.0

    def test_zero_frequency_zero_loss(self):
        rng = np.random.default_rng(0)
        m = kernels.simulate_annual_losses(
            np.array([0.0]),
            np.array([100.0]),
            n_sims=1000,
            lmp_usd_mwh=np.array([40.0]),
            restoration_median_h=24,
            restoration_beta=0.5,
            restoration_max_h=720,
            repair_fixed_usd=5000,
            repair_per_mw_usd=0.0,
            include_lost_revenue=True,
            include_repair_cost=True,
            rng=rng,
        )
        assert m.shape == (1000, 1)
        assert (m == 0).all()

    def test_losses_nonneg_and_shape(self):
        rng = np.random.default_rng(1)
        m = kernels.simulate_annual_losses(
            np.array([2.0, 5.0]),
            np.array([100.0, 200.0]),
            n_sims=2000,
            lmp_usd_mwh=np.array([40.0, 40.0]),
            restoration_median_h=24,
            restoration_beta=0.5,
            restoration_max_h=720,
            repair_fixed_usd=5000,
            repair_per_mw_usd=0.0,
            include_lost_revenue=True,
            include_repair_cost=True,
            rng=rng,
        )
        assert m.shape == (2000, 2)
        assert (m >= 0).all()
        # higher-frequency, higher-capacity asset loses more on average
        assert m[:, 1].mean() > m[:, 0].mean()


@pytest.fixture
def impact():
    rows = []
    for a, base in [("G1", 0.05), ("G2", 0.08)]:
        for d in range(30):
            rows.append(
                {
                    "asset_id": a,
                    "date": d,
                    "hazard": "wind",
                    "outage_probability": base,
                    "derate_fraction": 0.1,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def registry():
    return pd.DataFrame(
        {
            "asset_id": ["G1", "G2"],
            "asset_type": ["generation", "generation"],
            "capacity_mw": [100.0, 200.0],
        }
    )


class TestLossPipeline:
    def test_output_schemas(self, impact, registry):
        res = LossPipeline(LossConfig(n_sims=2000)).run(impact, registry)
        assert list(res.asset_loss.columns) == [f.name for f in ASSET_LOSS_SCHEMA.fields]
        assert list(res.portfolio_loss.columns) == [f.name for f in PORTFOLIO_LOSS_SCHEMA.fields]

    def test_sample_shapes(self, impact, registry):
        res = LossPipeline(LossConfig(n_sims=2000)).run(impact, registry)
        assert res.portfolio_samples.shape == (2000,)
        assert res.asset_samples.shape == (2000, 2)
        assert len(res.portfolio_loss) == 2000

    def test_aal_nonneg_and_reproducible(self, impact, registry):
        cfg = LossConfig(n_sims=3000, seed=42)
        a = LossPipeline(cfg).run(impact, registry).portfolio_samples.mean()
        b = LossPipeline(cfg).run(impact, registry).portfolio_samples.mean()
        assert a >= 0 and a == pytest.approx(b)  # same seed → identical

    def test_capacityless_asset_uses_default(self, impact):
        reg = pd.DataFrame(
            {
                "asset_id": ["G1", "G2"],
                "asset_type": ["transmission", "transmission"],
                "capacity_mw": [None, None],
            }
        )
        res = LossPipeline(LossConfig(n_sims=1000)).run(impact, reg)
        assert (res.asset_loss["capacity_mw"] == LossConfig().default_capacity_mw).all()

    def test_market_lmp_overrides(self, impact, registry):
        market = pd.DataFrame({"asset_id": ["G1", "G2"], "lmp_usd_mwh": [200.0, 200.0]})
        hi = (
            LossPipeline(LossConfig(n_sims=2000, seed=7))
            .run(impact, registry, market=market)
            .portfolio_samples.mean()
        )
        lo = (
            LossPipeline(LossConfig(n_sims=2000, seed=7, lmp_usd_mwh=40.0))
            .run(impact, registry)
            .portfolio_samples.mean()
        )
        assert hi > lo  # higher LMP → higher lost-revenue severity

    def test_empty_input(self, registry):
        res = LossPipeline().run(pd.DataFrame(columns=["asset_id", "outage_probability"]), registry)
        assert res.asset_loss.empty and res.portfolio_samples.size == 0


class TestModelDepth:
    def test_secondary_uncertainty_fattens_tail_preserves_aal(self, impact, registry):
        base = (
            LossPipeline(LossConfig(n_sims=20000, severity_cov=0.0, seed=3))
            .run(impact, registry)
            .portfolio_samples
        )
        sec = (
            LossPipeline(LossConfig(n_sims=20000, severity_cov=1.0, seed=3))
            .run(impact, registry)
            .portfolio_samples
        )
        assert sec.mean() == pytest.approx(base.mean(), rel=0.06)  # AAL preserved
        assert np.percentile(sec, 99.5) > np.percentile(base, 99.5)  # tail heavier

    def test_frequency_scale(self, impact, registry):
        lo = (
            LossPipeline(LossConfig(n_sims=5000, frequency_scale=0.5, seed=1))
            .run(impact, registry)
            .portfolio_samples.mean()
        )
        hi = (
            LossPipeline(LossConfig(n_sims=5000, frequency_scale=1.5, seed=1))
            .run(impact, registry)
            .portfolio_samples.mean()
        )
        assert hi > lo
