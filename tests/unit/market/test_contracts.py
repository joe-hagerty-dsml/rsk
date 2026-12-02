"""Tests for market.* schema registration and config validation."""

from __future__ import annotations

import pytest

import rsk.market.contracts  # noqa: F401  (registers schemas)
from hazard_platform.schemas._registry import get_schema, list_schemas
from rsk.market.config import MarketConfig, ReliabilityWeights


class TestMarketSchema:
    def test_registered(self):
        assert "market.economic_exposure" in list_schemas("market")

    def test_fields(self):
        names = [f.name for f in get_schema("market", "economic_exposure").fields]
        for col in (
            "asset_id",
            "date",
            "hazard",
            "capacity_mw",
            "energy_at_risk_mwh",
            "lmp_usd_mwh",
            "dollar_risk",
            "reliability_score",
        ):
            assert col in names

    def test_metadata_envelope(self):
        names = [f.name for f in get_schema("market", "economic_exposure").fields]
        for col in ("canonical_crs", "source", "run_id", "processing_timestamp"):
            assert col in names


class TestConfigValidation:
    def test_reliability_weights_must_sum_to_one(self):
        with pytest.raises(ValueError):
            ReliabilityWeights(outage=0.8, derate=0.8)

    def test_defaults(self):
        cfg = MarketConfig()
        assert cfg.default_lmp_usd_mwh == 40.0
        assert cfg.hours_at_risk_per_day == 24.0
        assert cfg.reliability_weights.outage == 0.7
