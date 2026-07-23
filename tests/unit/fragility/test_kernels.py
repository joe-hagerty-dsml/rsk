"""Unit tests for fragility kernels — monotonicity and bounds."""

from __future__ import annotations

import numpy as np
import pytest

from rsk.fragility import kernels


class TestOutageProbability:
    def test_monotonic_non_decreasing(self):
        idx = np.linspace(0.0, 1.0, 25)
        p = kernels.outage_probability(idx, median=0.5, beta=0.35)
        assert np.all(np.diff(p) >= -1e-12)

    def test_bounded_unit_interval(self):
        idx = np.linspace(0.0, 1.0, 25)
        p = kernels.outage_probability(idx, median=0.5, beta=0.35)
        assert p.min() >= 0.0 and p.max() <= 1.0

    def test_zero_index_zero_probability(self):
        p = kernels.outage_probability(np.array([0.0, -0.1]), median=0.5, beta=0.4)
        assert np.all(p == 0.0)

    def test_half_probability_at_median(self):
        p = kernels.outage_probability(np.array([0.5]), median=0.5, beta=0.4)
        assert p[0] == pytest.approx(0.5, abs=1e-9)

    def test_scalar_input(self):
        p = kernels.outage_probability(0.5, median=0.5, beta=0.4)
        assert float(p) == pytest.approx(0.5, abs=1e-9)


class TestPiecewise:
    def test_bounds_and_interpolation(self):
        idx = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        d = kernels.derate_fraction(idx, [0.0, 0.5, 1.0], [0.0, 0.0, 0.6])
        assert d.min() >= 0.0 and d.max() <= 1.0
        # flat below the knee, linear above
        assert d[0] == 0.0 and d[1] == 0.0 and d[2] == 0.0
        assert d[4] == pytest.approx(0.6)

    def test_monotonic(self):
        idx = np.linspace(0, 1, 20)
        f = kernels.flow_reduction(idx, [0.0, 0.5, 1.0], [0.0, 0.0, 0.5])
        assert np.all(np.diff(f) >= -1e-12)

    def test_clips_out_of_range_response(self):
        # ys above 1 get clipped
        idx = np.array([1.0])
        d = kernels.piecewise_response(idx, [0.0, 1.0], [0.0, 5.0])
        assert d[0] == 1.0
