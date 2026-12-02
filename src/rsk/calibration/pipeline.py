"""Calibration pipeline: fit the loss model to observed experience."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rsk.calibration import kernels, observations
from rsk.calibration.config import CalibrationConfig
from rsk.calibration.schemas import FIT_REPORT_SCHEMA, PARAMETERS_SCHEMA
from rsk.loss.config import LossConfig
from rsk.loss.kernels import annual_event_frequency
from rsk.schemas import stamp_envelope

logger = logging.getLogger(__name__)


@dataclass
class CalibrationResult:
    """Fitted loss config + the fitted parameters + a goodness-of-fit report."""

    fitted_config: LossConfig
    parameters: pd.DataFrame
    fit_report: pd.DataFrame
    values: dict


def _cols(schema) -> list[str]:
    return [f.name for f in schema.fields]


class CalibrationPipeline:
    """Fit frequency + severity (duration, secondary uncertainty) to real events."""

    name = "calibration"

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()
        self.model_version = self.config.model_version

    def run(
        self,
        events: pd.DataFrame,
        exposure_years: float,
        *,
        base_config: LossConfig | None = None,
        impact: pd.DataFrame | None = None,
    ) -> CalibrationResult:
        """Fit the loss model to an observed-events table + exposure.

        Args:
            events: one row per observed outage event (``loss_usd``, ``outage_hours``).
            exposure_years: total asset-years the events were observed over.
            base_config: prior ``LossConfig`` (fitted params overlay it).
            impact: optional ``impact.asset_impact`` — needed to fit ``frequency_scale``
                (aligns the hazard-derived frequency to the observed rate).
        """
        cfg = self.config
        base = base_config or LossConfig()
        ev = observations.validate_events(events)
        obs = observations.summarize(ev, exposure_years)
        n = obs["n_events"]
        run_id = uuid.uuid4().hex
        enough = n >= cfg.min_events

        durs = ev["outage_hours"].dropna().to_numpy()
        losses = ev["loss_usd"].dropna().to_numpy()

        # --- severity: restoration duration (lognormal MLE) ---
        if cfg.fit_duration and enough and durs.size >= 2:
            median_h, beta = kernels.fit_lognormal(durs)
        else:
            median_h, beta = base.restoration.median_hours, base.restoration.beta

        # --- secondary uncertainty: residual CoV beyond the duration variance ---
        dur_cov = kernels.coefficient_of_variation(durs)
        loss_cov = kernels.coefficient_of_variation(losses)
        if cfg.fit_severity_cov and enough:
            severity_cov = float(np.sqrt(max(0.0, loss_cov**2 - dur_cov**2)))
        else:
            severity_cov = base.severity_cov

        # --- frequency scale (needs the hazard-derived base rate) ---
        frequency_scale = base.frequency_scale
        base_lambda = None
        if cfg.fit_frequency and impact is not None and not impact.empty:
            mean_daily = impact.groupby("asset_id")["outage_probability"].mean().to_numpy()
            base_lambda = float(annual_event_frequency(mean_daily, cap=base.frequency_cap_per_year).mean())
            if base_lambda > 0:
                frequency_scale = obs["frequency"] / base_lambda

        fitted = base.model_copy(
            update={
                "frequency_scale": float(frequency_scale),
                "severity_cov": float(severity_cov),
                "restoration": base.restoration.model_copy(
                    update={"median_hours": float(median_h), "beta": float(beta)}
                ),
            }
        )

        # --- parameters table ---
        prm = [
            ("frequency_scale", base.frequency_scale, frequency_scale, "poisson_mle"),
            ("restoration_median_h", base.restoration.median_hours, median_h, "lognormal_mle"),
            ("restoration_beta", base.restoration.beta, beta, "lognormal_mle"),
            ("severity_cov", base.severity_cov, severity_cov, "residual_cov"),
        ]
        parameters = pd.DataFrame(
            [
                {
                    "parameter": p,
                    "prior_value": float(pr),
                    "fitted_value": float(fv),
                    "method": mt,
                    "n_events": float(n),
                }
                for p, pr, fv, mt in prm
            ]
        )
        parameters = stamp_envelope(
            parameters, source="calibration", model_version=self.model_version, config=cfg, run_id=run_id
        )[_cols(PARAMETERS_SCHEMA)]

        # --- goodness of fit: observed vs the fitted model's implied moments ---
        implied_mean_dur = median_h * np.exp(0.5 * beta**2)
        implied_loss_cov = float(np.sqrt(dur_cov**2 + severity_cov**2))
        report_rows = [
            ("mean_duration_h", obs["mean_duration_h"], implied_mean_dur),
            ("loss_cov", loss_cov, implied_loss_cov),
        ]
        if base_lambda is not None:
            report_rows.insert(0, ("frequency", obs["frequency"], base_lambda * frequency_scale))
        fit_report = pd.DataFrame(
            [
                {
                    "metric": m,
                    "observed": float(o),
                    "modeled": float(mo),
                    "relative_error": kernels.relative_error(mo, o),
                }
                for m, o, mo in report_rows
            ]
        )
        fit_report = stamp_envelope(
            fit_report, source="calibration", model_version=self.model_version, config=cfg, run_id=run_id
        )[_cols(FIT_REPORT_SCHEMA)]

        values = {
            "n_events": n,
            "observed_frequency": obs["frequency"],
            "fitted_median_h": median_h,
            "fitted_beta": beta,
            "fitted_severity_cov": severity_cov,
            "frequency_scale": frequency_scale,
        }
        logger.info(
            "calibration: %d events → median=%.1fh beta=%.2f cov=%.2f freq_scale=%.2f",
            int(n),
            median_h,
            beta,
            severity_cov,
            frequency_scale,
        )
        return CalibrationResult(
            fitted_config=fitted, parameters=parameters, fit_report=fit_report, values=values
        )
