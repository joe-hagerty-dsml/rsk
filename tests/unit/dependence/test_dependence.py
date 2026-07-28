"""Unit tests for the dependence (copula) engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsk.dependence import DependenceConfig, DependencePipeline, kernels
from rsk.dependence.schemas import CORRELATED_LOSS_SCHEMA, TAIL_COMPARISON_SCHEMA
from rsk.loss import LossConfig, LossPipeline


class TestKernels:
    def test_spatial_correlation_properties(self):
        lats = np.array([41.0, 41.0, 45.0])
        lons = np.array([-71.0, -71.1, -80.0])
        c = kernels.spatial_correlation(lats, lons, length_km=100.0)
        assert np.allclose(np.diag(c), 1.0)          # unit diagonal
        assert c[0, 1] > c[0, 2]                       # near pair more correlated
        assert np.allclose(c, c.T)                     # symmetric

    def test_copula_preserves_marginals(self):
        rng = np.random.default_rng(0)
        x = rng.lognormal(10, 1.0, size=(5000, 4))
        corr = kernels.flat_correlation(4, 0.5)
        out = kernels.gaussian_copula_reorder(x, corr, rng)
        # each column is a permutation of the original marginal (sorted equal)
        for a in range(4):
            assert np.allclose(np.sort(out[:, a]), np.sort(x[:, a]))

    def test_correlation_raises_tail(self):
        rng = np.random.default_rng(1)
        x = rng.lognormal(10, 1.2, size=(20000, 10))
        indep = x.sum(axis=1)
        corr = kernels.flat_correlation(10, 0.7)
        out = kernels.gaussian_copula_reorder(x, corr, rng)
        dep = out.sum(axis=1)
        assert np.percentile(dep, 99) > np.percentile(indep, 99)  # fatter tail
        assert dep.mean() == pytest.approx(indep.mean(), rel=0.01)  # same AAL

    def test_t_copula_preserves_marginals_and_fattens_vs_gaussian(self):
        rng = np.random.default_rng(2)
        x = rng.lognormal(10, 1.2, size=(30000, 8))
        corr = kernels.flat_correlation(8, 0.5)
        t = kernels.t_copula_reorder(x, corr, np.random.default_rng(2), df=3)
        g = kernels.gaussian_copula_reorder(x, corr, np.random.default_rng(2))
        # marginals preserved
        for a in range(8):
            assert np.allclose(np.sort(t[:, a]), np.sort(x[:, a]))
        # t-copula (tail dependence) → heavier joint tail than gaussian
        assert np.percentile(t.sum(axis=1), 99.5) > np.percentile(g.sum(axis=1), 99.5)


@pytest.fixture
def loss_result():
    ids = [f"A{i}" for i in range(12)]
    rows = [{"asset_id": a, "date": d, "hazard": "wind",
             "outage_probability": 0.08, "derate_fraction": 0.1}
            for a in ids for d in range(20)]
    reg = pd.DataFrame({
        "asset_id": ids, "asset_type": ["generation"] * 12,
        "capacity_mw": [100.0] * 12,
        "centroid_lat": [41.8 + 0.005 * i for i in range(12)],
        "centroid_lon": [-71.4 + 0.005 * i for i in range(12)],
    })
    res = LossPipeline(LossConfig(n_sims=8000)).run(pd.DataFrame(rows), reg)
    return res, reg


class TestDependencePipeline:
    def test_schemas(self, loss_result):
        res, reg = loss_result
        out = DependencePipeline().run(res, reg)
        assert list(out.correlated_portfolio_loss.columns) == \
            [f.name for f in CORRELATED_LOSS_SCHEMA.fields]
        assert list(out.tail_comparison.columns) == \
            [f.name for f in TAIL_COMPARISON_SCHEMA.fields]

    def test_tail_uplift(self, loss_result):
        res, reg = loss_result
        out = DependencePipeline(DependenceConfig(base_rho=0.6, use_spatial=False)).run(res, reg)
        comp = out.tail_comparison.set_index("metric")
        assert comp.loc["AAL", "uplift_ratio"] == pytest.approx(1.0, abs=0.02)
        assert comp.loc["PML_250", "uplift_ratio"] > 1.05   # correlation fattens tail

    def test_empty(self):
        from rsk.loss.pipeline import LossResult
        empty = LossResult(asset_loss=pd.DataFrame(), portfolio_loss=pd.DataFrame(),
                           portfolio_samples=np.zeros(0), asset_samples=np.zeros((0, 0)),
                           asset_ids=[])
        out = DependencePipeline().run(empty, pd.DataFrame())
        assert out.portfolio_samples.size == 0
