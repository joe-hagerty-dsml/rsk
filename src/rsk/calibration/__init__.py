"""Calibration harness: fit the loss model's parameters to observed experience.

Given an observed-events table (per-event ``loss_usd`` / ``outage_hours``) plus
the exposure (asset-years) it was drawn from, fit the loss model's frequency and
severity parameters — Poisson rate (``frequency_scale``), lognormal restoration
duration (``median_hours``, ``beta``), and secondary-uncertainty CoV
(``severity_cov``) — and report goodness of fit vs the observed moments.
"""

from __future__ import annotations

from rsk.calibration import contracts  # noqa: F401  (registers calibration.* schemas)
from rsk.calibration.config import CalibrationConfig
from rsk.calibration.pipeline import CalibrationPipeline, CalibrationResult

__all__ = ["CalibrationConfig", "CalibrationPipeline", "CalibrationResult"]
