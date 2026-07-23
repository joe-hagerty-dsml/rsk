"""Unit tests for the actuarial metrics engine."""

from __future__ import annotations

import numpy as np
import pytest

from rsk.metrics import MetricsConfig, MetricsPipeline
from rsk.metrics import kernels
from rsk.metrics.schemas import EP_CURVE_SCHEMA, SUMMARY_SCHEMA


@pytest.fixture
def samples():
    # a right-skewed loss distribution
    rng = np.random.default_rng(0)
    return rng.lognormal(mean=13.0, sigma=1.0, size=50_000)


class TestKernels:
    def test_aal_is_mean(self, samples):
        assert kernels.aal(samples) == pytest.approx(samples.mean())

    def test_return_period_loss_monotonic(self, samples):
        rps = np.array([2, 10, 100, 500], dtype=float)
        losses = kernels.return_period_loss(samples, rps)
        assert np.all(np.diff(losses) > 0)   # longer RP → larger loss

    def test_pml_matches_quantile(self, samples):
        assert kernels.pml(samples, 250) == pytest.approx(
            np.percentile(samples, 100 * (1 - 1 / 250)), rel=1e-9)

    def test_var_le_tvar(self, samples):
        assert kernels.value_at_risk(samples, 0.99) <= kernels.tail_value_at_risk(samples, 0.99)

    def test_exceedance_curve_shape_and_monotonic(self, samples):
        losses, eps = kernels.exceedance_curve(samples, n_points=100)
        assert len(losses) == len(eps) == 100
        assert np.all(np.diff(losses) <= 1e-6)      # loss descending
        assert np.all(np.diff(eps) >= -1e-12)       # EP ascending

    def test_empty(self):
        assert kernels.aal(np.zeros(0)) == 0.0
        assert kernels.pml(np.zeros(0)) == 0.0


class TestMetricsPipeline:
    def test_output_schemas(self, samples):
        res = MetricsPipeline().run(samples)
        assert list(res.ep_curve.columns) == [f.name for f in EP_CURVE_SCHEMA.fields]
        assert list(res.summary.columns) == [f.name for f in SUMMARY_SCHEMA.fields]

    def test_summary_has_headline_metrics(self, samples):
        res = MetricsPipeline().run(samples)
        for m in ("AAL", "PML_250", "VaR_0.99", "TVaR_0.99"):
            assert m in res.values

    def test_metric_ordering(self, samples):
        v = MetricsPipeline().run(samples).values
        assert v["AAL"] <= v["VaR_0.99"] <= v["TVaR_0.99"]
        assert v["RP2_loss"] <= v["RP100_loss"] <= v["RP500_loss"]

    def test_configurable_return_periods(self, samples):
        cfg = MetricsConfig(return_periods=[10, 1000], pml_return_period=1000)
        v = MetricsPipeline(cfg).run(samples).values
        assert "RP10_loss" in v and "RP1000_loss" in v and "PML_1000" in v

    def test_ep_curve_points_configurable(self, samples):
        res = MetricsPipeline(MetricsConfig(ep_curve_points=50)).run(samples)
        assert len(res.ep_curve) == 50
