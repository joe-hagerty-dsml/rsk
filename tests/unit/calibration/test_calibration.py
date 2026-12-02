"""Unit tests for the calibration harness.

The keystone is a *parameter-recovery* test: generate a synthetic observed-events
table from KNOWN parameters, calibrate, and assert the fitted parameters recover
the truth within sampling tolerance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsk.calibration import CalibrationConfig, CalibrationPipeline, kernels, observations
from rsk.calibration.schemas import FIT_REPORT_SCHEMA, PARAMETERS_SCHEMA
from rsk.loss import LossConfig


class TestKernels:
    def test_fit_poisson_rate(self):
        assert kernels.fit_poisson_rate(30, 10.0) == pytest.approx(3.0)
        assert kernels.fit_poisson_rate(5, 0.0) == 0.0

    def test_fit_lognormal_recovers_params(self):
        rng = np.random.default_rng(0)
        x = rng.lognormal(np.log(24.0), 0.6, size=50_000)
        median, beta = kernels.fit_lognormal(x)
        assert median == pytest.approx(24.0, rel=0.02)
        assert beta == pytest.approx(0.6, rel=0.02)

    def test_fit_lognormal_degenerate(self):
        assert kernels.fit_lognormal(np.array([])) == (0.0, 0.0)
        assert kernels.fit_lognormal(np.array([12.0])) == (12.0, 0.0)

    def test_coefficient_of_variation(self):
        rng = np.random.default_rng(1)
        x = rng.normal(100.0, 20.0, size=100_000)
        assert kernels.coefficient_of_variation(x) == pytest.approx(0.2, rel=0.02)
        assert kernels.coefficient_of_variation(np.array([5.0])) == 0.0

    def test_relative_error(self):
        assert kernels.relative_error(11.0, 10.0) == pytest.approx(0.1)
        assert kernels.relative_error(1.0, 0.0) == 0.0


class TestObservations:
    def test_validate_events_fills_missing_columns(self):
        df = observations.validate_events(pd.DataFrame({"loss_usd": [1.0, 2.0]}))
        assert list(df.columns[:3]) == observations.EVENT_COLUMNS
        assert (df["asset_id"] == "portfolio").all()
        assert df["outage_hours"].isna().all()

    def test_summarize(self):
        ev = pd.DataFrame({"loss_usd": [100.0, 300.0], "outage_hours": [10.0, 30.0]})
        s = observations.summarize(ev, exposure_years=4.0)
        assert s["n_events"] == 2
        assert s["frequency"] == pytest.approx(0.5)
        assert s["mean_loss"] == pytest.approx(200.0)
        assert s["aal"] == pytest.approx(100.0)
        assert s["mean_duration_h"] == pytest.approx(20.0)

    def test_simulate_events_empty_when_no_events(self):
        rng = np.random.default_rng(0)
        df = observations.simulate_events(
            frequency=0.0,
            exposure_years=1.0,
            duration_median_h=24.0,
            duration_beta=0.6,
            severity_cov=0.5,
            capacity_mw=30.0,
            lmp_usd_mwh=40.0,
            rng=rng,
        )
        assert df.empty


class TestCalibrationRecovery:
    """Generate from known params → calibrate → recover the truth."""

    TRUE = dict(
        frequency=2.0,
        duration_median_h=36.0,
        duration_beta=0.5,
        severity_cov=0.4,
        capacity_mw=50.0,
        lmp_usd_mwh=45.0,
    )

    def _events(self, exposure_years: float) -> pd.DataFrame:
        rng = np.random.default_rng(20260728)
        return observations.simulate_events(
            exposure_years=exposure_years,
            rng=rng,
            **self.TRUE,
        )

    def test_recovers_severity_parameters(self):
        events = self._events(exposure_years=4000.0)  # many events → tight recovery
        res = CalibrationPipeline().run(events, exposure_years=4000.0)

        assert res.values["fitted_median_h"] == pytest.approx(36.0, rel=0.05)
        assert res.values["fitted_beta"] == pytest.approx(0.5, rel=0.08)
        # residual CoV should recover the injected multiplier CoV
        assert res.values["fitted_severity_cov"] == pytest.approx(0.4, rel=0.15)

    def test_recovers_frequency_scale_with_impact(self):
        exposure = 4000.0
        events = self._events(exposure_years=exposure)
        # impact whose derived base-lambda is 1/yr, so freq_scale should ~= 2.0
        # annual_event_frequency = mean_daily * 365; solve mean_daily for lambda=1
        impact = pd.DataFrame(
            {
                "asset_id": ["portfolio"] * 3,
                "outage_probability": [1.0 / 365.0] * 3,
            }
        )
        res = CalibrationPipeline().run(events, exposure_years=exposure, impact=impact)
        assert res.values["frequency_scale"] == pytest.approx(2.0, rel=0.1)

    def test_fitted_config_is_a_valid_lossconfig(self):
        events = self._events(exposure_years=2000.0)
        res = CalibrationPipeline().run(events, exposure_years=2000.0)
        assert isinstance(res.fitted_config, LossConfig)
        assert res.fitted_config.restoration.median_hours == pytest.approx(36.0, rel=0.08)

    def test_fit_report_low_relative_error(self):
        events = self._events(exposure_years=2000.0)
        res = CalibrationPipeline().run(events, exposure_years=2000.0)
        # GoF metrics reproduce the observed moments (by construction, tight)
        assert (res.fit_report["relative_error"].abs() < 0.05).all()

    def test_output_frames_match_schema_columns(self):
        events = self._events(exposure_years=1000.0)
        res = CalibrationPipeline().run(events, exposure_years=1000.0)
        assert list(res.parameters.columns) == [f.name for f in PARAMETERS_SCHEMA.fields]
        assert list(res.fit_report.columns) == [f.name for f in FIT_REPORT_SCHEMA.fields]
        assert len(res.parameters) == 4  # freq_scale, median, beta, sev_cov


class TestCalibrationGuards:
    def test_too_few_events_falls_back_to_prior(self):
        events = pd.DataFrame(
            {
                "loss_usd": [1000.0, 2000.0],
                "outage_hours": [10.0, 20.0],
            }
        )
        base = LossConfig()
        res = CalibrationPipeline(CalibrationConfig(min_events=5)).run(
            events,
            exposure_years=2.0,
            base_config=base,
        )
        # below min_events → severity params keep their priors
        assert res.values["fitted_median_h"] == base.restoration.median_hours
        assert res.values["fitted_beta"] == base.restoration.beta
        assert res.values["fitted_severity_cov"] == base.severity_cov
