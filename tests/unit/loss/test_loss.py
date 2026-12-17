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


class TestFrequencyMixing:
    """A shared year-to-year shock on the frequency.

    The property that makes it safe to turn on is that it moves the
    spread and the dependence without moving the mean, so every test
    here is a statement about one of those three.
    """

    @staticmethod
    def _counts(cv, n_sims=40_000, lam=2.0, n_assets=2, seed=0):
        rng = np.random.default_rng(seed)
        factor = kernels.common_frequency_factor(n_sims, cv, np.random.default_rng(seed + 1))
        out = np.zeros((n_sims, n_assets))
        for a in range(n_assets):
            rate = lam if factor is None else lam * factor
            out[:, a] = rng.poisson(rate, size=n_sims)
        return out

    def test_a_zero_cv_is_no_mixing_at_all(self):
        """Not approximately off - off, so an existing study is unchanged."""
        assert kernels.common_frequency_factor(100, 0.0, np.random.default_rng(0)) is None

    def test_the_multiplier_has_mean_one(self):
        f = kernels.common_frequency_factor(200_000, 0.4, np.random.default_rng(0))
        assert f.mean() == pytest.approx(1.0, abs=0.01)
        assert f.std() == pytest.approx(0.4, abs=0.01)

    def test_mixing_leaves_the_expected_count_alone(self):
        """The whole reason cv can be raised without re-deriving a premium."""
        plain = self._counts(0.0).mean()
        mixed = self._counts(0.5).mean()
        assert mixed == pytest.approx(plain, rel=0.03)

    def test_the_variance_is_the_negative_binomial_one(self):
        """Var[N] = lambda + cv^2 lambda^2 is the closed form for a
        gamma-mixed Poisson, and it is worth checking rather than
        assuming: it is the only evidence the mixer is a gamma."""
        lam, cv = 2.0, 0.5
        got = self._counts(cv, lam=lam)[:, 0].var()
        assert got == pytest.approx(lam + cv**2 * lam**2, rel=0.06)

    def test_mixing_is_what_makes_two_assets_dependent(self):
        """Without it a portfolio diversifies away volatility it should
        not have, which is the failure this feature exists to fix."""
        plain = self._counts(0.0)
        mixed = self._counts(0.5)
        assert abs(np.corrcoef(plain[:, 0], plain[:, 1])[0, 1]) < 0.02
        assert np.corrcoef(mixed[:, 0], mixed[:, 1])[0, 1] > 0.2

    def test_the_kernel_refuses_a_factor_of_the_wrong_length(self):
        with pytest.raises(ValueError, match="one multiplier per simulated year"):
            kernels.simulate_annual_losses(
                np.array([1.0]),
                np.array([100.0]),
                n_sims=10,
                lmp_usd_mwh=np.array([40.0]),
                restoration_median_h=24,
                restoration_beta=0.5,
                restoration_max_h=720,
                repair_fixed_usd=0.0,
                repair_per_mw_usd=0.0,
                include_lost_revenue=True,
                include_repair_cost=False,
                rng=np.random.default_rng(0),
                common_factor=np.ones(7),
            )

    def test_the_pipeline_fattens_its_tail_without_moving_its_mean(self):
        registry = pd.DataFrame(
            {
                "asset_id": [f"a{i}" for i in range(40)],
                "capacity_mw": [50.0] * 40,
                "asset_type": ["overhead_line"] * 40,
            }
        )
        impact = pd.DataFrame(
            {
                "asset_id": registry["asset_id"],
                "outage_probability": [0.004] * 40,
            }
        )
        plain = LossPipeline(LossConfig(n_sims=20_000, seed=3)).run(impact, registry)
        mixed = LossPipeline(LossConfig(n_sims=20_000, seed=3, mixing={"cv": 0.6})).run(impact, registry)
        a, b = plain.portfolio_samples, mixed.portfolio_samples
        assert b.mean() == pytest.approx(a.mean(), rel=0.05)
        assert np.quantile(b, 0.99) > np.quantile(a, 0.99) * 1.15

    def test_the_shock_is_shared_across_perils_not_redrawn_per_peril(self):
        """Two hazards in one run have to see the same bad years, or the
        perils come out independent and the dependence is a fiction."""
        registry = pd.DataFrame(
            {
                "asset_id": ["a0", "a1"],
                "capacity_mw": [50.0, 50.0],
                "asset_type": ["overhead_line"] * 2,
            }
        )
        impact = pd.DataFrame(
            {
                "asset_id": ["a0", "a1", "a0", "a1"],
                "hazard": ["wind", "wind", "ice", "ice"],
                "outage_probability": [0.02, 0.02, 0.02, 0.02],
            }
        )
        cfg = LossConfig(n_sims=20_000, seed=5, mixing={"cv": 0.8})
        res = LossPipeline(cfg).run(impact, registry)
        # Both assets ride the same shock, so their annual losses move
        # together far more than independent draws would allow.
        s = res.asset_samples
        assert np.corrcoef(s[:, 0], s[:, 1])[0, 1] > 0.15
