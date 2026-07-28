"""Unit tests for the UQ / sensitivity engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsk.uq import UQConfig, UQPipeline, kernels
from rsk.uq.schemas import CONVERGENCE_SCHEMA, SENSITIVITY_SCHEMA, SOBOL_SCHEMA


class TestKernels:
    def test_mc_standard_error(self):
        s = np.random.default_rng(0).normal(100, 10, 10_000)
        se = kernels.mc_standard_error(s)
        assert se == pytest.approx(10 / np.sqrt(10_000), rel=0.1)

    def test_bootstrap_ci_brackets_point(self):
        rng = np.random.default_rng(0)
        s = rng.lognormal(10, 1.0, 5_000)
        lo, pt, hi = kernels.bootstrap_ci(s, lambda x: float(x.mean()),
                                          n_boot=300, alpha=0.1, rng=rng)
        assert lo <= pt <= hi

    def test_sobol_recovers_linear_ranking(self):
        # f = 3*x0 + 1*x1, x in [0,1] -> Var contributions 9:1 -> S0~0.9, S1~0.1
        def model(m):
            return 3.0 * m[:, 0] + 1.0 * m[:, 1]
        bounds = np.array([[0.0, 1.0], [0.0, 1.0]])
        si, sti = kernels.sobol_indices(model, bounds, n_base=6000,
                                        rng=np.random.default_rng(0))
        assert si[0] > si[1]                       # x0 dominates
        assert si[0] == pytest.approx(0.9, abs=0.12)
        assert sti[0] > sti[1]                     # total ranking agrees
        # additive model: total ≈ first-order (no interactions), within noise
        assert sti[0] == pytest.approx(si[0], abs=0.12)


@pytest.fixture
def impact_registry():
    ids = [f"A{i}" for i in range(8)]
    rows = [{"asset_id": a, "date": d, "hazard": "wind",
             "outage_probability": 0.07, "derate_fraction": 0.1}
            for a in ids for d in range(20)]
    reg = pd.DataFrame({"asset_id": ids, "asset_type": ["generation"] * 8,
                        "capacity_mw": [100.0] * 8})
    return pd.DataFrame(rows), reg


class TestUQPipeline:
    def test_schemas(self, impact_registry):
        impact, reg = impact_registry
        res = UQPipeline(UQConfig(sobol_n_base=16, sobol_n_sims=1000, bootstrap_n=100)).run(impact, reg)
        assert list(res.convergence.columns) == [f.name for f in CONVERGENCE_SCHEMA.fields]
        assert list(res.sensitivity.columns) == [f.name for f in SENSITIVITY_SCHEMA.fields]
        assert list(res.sobol.columns) == [f.name for f in SOBOL_SCHEMA.fields]

    def test_convergence_ci_brackets(self, impact_registry):
        impact, reg = impact_registry
        res = UQPipeline(UQConfig(sobol_n_base=16, sobol_n_sims=1000, bootstrap_n=200)).run(impact, reg)
        c = res.convergence
        assert (c["ci_low_usd"] <= c["point_usd"]).all()
        assert (c["point_usd"] <= c["ci_high_usd"]).all()

    def test_sobol_indices_bounded(self, impact_registry):
        impact, reg = impact_registry
        res = UQPipeline(UQConfig(sobol_n_base=24, sobol_n_sims=1200)).run(impact, reg)
        assert res.sobol["first_order"].between(0, 1).all()
        assert res.sobol["total_order"].between(0, 1).all()
        assert res.sobol["total_order"].sum() > 0

    def test_tornado_ranked_and_positive(self, impact_registry):
        impact, reg = impact_registry
        res = UQPipeline(UQConfig(sobol_n_base=16, sobol_n_sims=1000)).run(impact, reg)
        assert (res.sensitivity["swing_usd"] >= 0).all()
        # sorted descending by swing
        sw = res.sensitivity["swing_usd"].to_numpy()
        assert (np.diff(sw) <= 1e-6).all()
        assert res.values["top_driver"] is not None
