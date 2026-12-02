"""Unit tests for the allocation / rate-making engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsk.allocation import AllocationConfig, AllocationPipeline, kernels
from rsk.allocation.schemas import ASSET_RATE_SCHEMA, SUMMARY_SCHEMA
from rsk.loss import LossConfig, LossPipeline


class TestKernels:
    def test_euler_tvar_is_coherent(self):
        # co-TVaR contributions sum exactly to the portfolio TVaR
        rng = np.random.default_rng(0)
        x = rng.lognormal(10, 1.0, size=(20000, 5))
        contrib = kernels.euler_tvar_allocation(x, 0.99)
        port = x.sum(axis=1)
        tvar = port[port >= np.percentile(port, 99)].mean()
        assert contrib.sum() == pytest.approx(tvar, rel=1e-9)

    def test_analytical_partials_match_finite_difference(self):
        freq = np.array([10.0, 20.0])
        cap = np.array([100.0, 200.0])
        lmp = np.array([40.0, 40.0])
        kw = dict(
            e_duration_h=30.0, repair_per_mw_usd=1000.0, include_lost_revenue=True, include_repair_cost=True
        )
        m = kernels.analytical_marginal_aal(freq, cap, lmp, **kw)
        h = 1e-4
        for key, bump in [
            ("d_lmp", ("lmp", lmp)),
            ("d_frequency", ("freq", freq)),
            ("d_capacity", ("cap", cap)),
        ]:
            args = {"freq": freq, "cap": cap, "lmp": lmp}
            args[bump[0]] = bump[1] + h
            m_hi = kernels.analytical_marginal_aal(args["freq"], args["cap"], args["lmp"], **kw)
            fd = (m_hi["aal"] - m["aal"]) / h
            assert np.allclose(m[key], fd, rtol=1e-4), key

    def test_expected_duration(self):
        assert kernels.expected_duration_h(24.0, 0.0) == pytest.approx(24.0)
        assert kernels.expected_duration_h(24.0, 0.6) > 24.0  # lognormal mean > median


@pytest.fixture
def loss_and_registry():
    ids = [f"G{i}" for i in range(5)]
    rows = [
        {"asset_id": a, "date": d, "hazard": "wind", "outage_probability": 0.06, "derate_fraction": 0.1}
        for a in ids
        for d in range(20)
    ]
    reg = pd.DataFrame(
        {"asset_id": ids, "asset_type": ["generation"] * 5, "capacity_mw": [100.0 + 40 * i for i in range(5)]}
    )
    lc = LossConfig(n_sims=20000, seed=2)
    return LossPipeline(lc).run(pd.DataFrame(rows), reg), reg, lc


class TestAllocationPipeline:
    def test_schemas(self, loss_and_registry):
        loss, reg, lc = loss_and_registry
        res = AllocationPipeline().run(loss, reg, loss_config=lc)
        assert list(res.asset_rate.columns) == [f.name for f in ASSET_RATE_SCHEMA.fields]
        assert list(res.summary.columns) == [f.name for f in SUMMARY_SCHEMA.fields]

    def test_euler_residual_zero(self, loss_and_registry):
        loss, reg, lc = loss_and_registry
        res = AllocationPipeline().run(loss, reg, loss_config=lc)
        assert abs(res.values["euler_residual"]) < 1.0
        assert res.values["total_capital_allocated"] == pytest.approx(res.values["portfolio_tvar"], rel=1e-6)

    def test_rate_decomposition(self, loss_and_registry):
        loss, reg, lc = loss_and_registry
        r = (
            AllocationPipeline(AllocationConfig(expense_loading=0.0))
            .run(loss, reg, loss_config=lc)
            .asset_rate
        )
        # technical = (pure premium + risk load) with no loading
        assert np.allclose(r["technical_rate"], r["pure_premium_rate"] + r["risk_load_rate"], rtol=1e-9)
        assert (r["technical_rate"] >= r["pure_premium_rate"]).all()  # risk load ≥ 0

    def test_cost_of_capital_scales_risk_load(self, loss_and_registry):
        loss, reg, lc = loss_and_registry
        lo = (
            AllocationPipeline(AllocationConfig(cost_of_capital=0.04))
            .run(loss, reg, loss_config=lc)
            .asset_rate["risk_load_rate"]
            .sum()
        )
        hi = (
            AllocationPipeline(AllocationConfig(cost_of_capital=0.12))
            .run(loss, reg, loss_config=lc)
            .asset_rate["risk_load_rate"]
            .sum()
        )
        assert hi == pytest.approx(3 * lo, rel=1e-6)

    def test_empty(self):
        from rsk.loss.pipeline import LossResult

        empty = LossResult(
            asset_loss=pd.DataFrame(),
            portfolio_loss=pd.DataFrame(),
            portfolio_samples=np.zeros(0),
            asset_samples=np.zeros((0, 0)),
            asset_ids=[],
        )
        assert AllocationPipeline().run(empty, pd.DataFrame()).asset_rate.empty
