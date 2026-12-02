"""Unit tests for market kernels."""

from __future__ import annotations

import numpy as np
import pytest

from rsk.market import kernels


class TestEnergyAtRisk:
    def test_full_outage(self):
        e = kernels.energy_at_risk_mwh(
            np.array([100.0]),
            np.array([1.0]),
            np.array([0.0]),
            24.0,
        )
        assert e[0] == pytest.approx(2400.0)

    def test_derate_on_surviving_capacity(self):
        # P_out=0, derate=0.5 -> 0.5 fraction
        e = kernels.energy_at_risk_mwh(
            np.array([200.0]),
            np.array([0.0]),
            np.array([0.5]),
            24.0,
        )
        assert e[0] == pytest.approx(2400.0)

    def test_combined_outage_and_derate(self):
        # P_out=0.5, derate=0.5 -> 0.5 + 0.5*0.5 = 0.75
        e = kernels.energy_at_risk_mwh(
            np.array([100.0]),
            np.array([0.5]),
            np.array([0.5]),
            10.0,
        )
        assert e[0] == pytest.approx(100.0 * 0.75 * 10.0)

    def test_nan_capacity_is_zero(self):
        e = kernels.energy_at_risk_mwh(
            np.array([np.nan]),
            np.array([1.0]),
            np.array([0.0]),
            24.0,
        )
        assert e[0] == 0.0


class TestDollarRisk:
    def test_product(self):
        r = kernels.dollar_risk(np.array([1000.0]), np.array([40.0]))
        assert r[0] == pytest.approx(40000.0)

    def test_negative_inputs_clipped(self):
        r = kernels.dollar_risk(np.array([-5.0]), np.array([40.0]))
        assert r[0] == 0.0


class TestReliabilityScore:
    def test_blend_and_bounds(self):
        s = kernels.reliability_score(
            np.array([0.5]),
            np.array([0.5]),
            w_outage=0.7,
            w_derate=0.3,
        )
        assert s[0] == pytest.approx(0.5)
        assert 0.0 <= s[0] <= 1.0

    def test_clipped_to_unit(self):
        s = kernels.reliability_score(
            np.array([1.0]),
            np.array([1.0]),
            w_outage=0.7,
            w_derate=0.3,
        )
        assert s[0] == 1.0
