"""Unit tests for the capital engine."""

from __future__ import annotations

import numpy as np
import pytest

from rsk.capital import CapitalConfig, CapitalPipeline
from rsk.capital import kernels
from rsk.capital.schemas import SUMMARY_SCHEMA


@pytest.fixture
def samples():
    return np.random.default_rng(0).lognormal(13, 1.0, 40_000)


class TestKernels:
    def test_economic_capital_is_risk_minus_aal(self, samples):
        ec = kernels.economic_capital(samples, 0.99, method="var")
        assert ec == pytest.approx(np.percentile(samples, 99) - samples.mean(), rel=1e-9)

    def test_tvar_ec_ge_var_ec(self, samples):
        assert kernels.economic_capital(samples, 0.99, method="tvar") >= \
            kernels.economic_capital(samples, 0.99, method="var")

    def test_capital_charge(self):
        assert kernels.capital_charge(1_000_000, 0.08) == pytest.approx(80_000)

    def test_empty(self):
        assert kernels.economic_capital(np.zeros(0), 0.99) == 0.0


class TestCapitalPipeline:
    def test_schema(self, samples):
        out = CapitalPipeline().run(samples)
        assert list(out.summary.columns) == [f.name for f in SUMMARY_SCHEMA.fields]

    def test_values_present_and_ordered(self, samples):
        v = CapitalPipeline().run(samples).values
        for m in ("reserve_aal", "economic_capital_tvar",
                  "solvency_capital_requirement", "risk_margin"):
            assert m in v
        # SCR at 99.5% exceeds economic capital at 99% (VaR basis)
        assert v["solvency_capital_requirement"] > v["economic_capital_var"]
        assert v["total_capital_need"] > v["reserve_aal"]

    def test_confidence_configurable(self, samples):
        low = CapitalPipeline(CapitalConfig(solvency_confidence=0.9)).run(samples).values
        high = CapitalPipeline(CapitalConfig(solvency_confidence=0.999)).run(samples).values
        assert high["solvency_capital_requirement"] > low["solvency_capital_requirement"]
