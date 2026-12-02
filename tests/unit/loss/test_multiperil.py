"""Multi-peril loss aggregation and per-hazard severity.

The loss engine simulates each hazard as its own event stream so that an
asset exposed to several perils accumulates all of them, and each peril
carries its own restoration duration and repair cost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsk.loss.config import (
    HazardSeverity,
    LossConfig,
    RepairCostModel,
)
from rsk.loss.pipeline import LossPipeline


@pytest.fixture
def registry():
    return pd.DataFrame(
        {
            "asset_id": ["A", "B"],
            "asset_type": ["transmission", "generation"],
            "capacity_mw": [50.0, 200.0],
        }
    )


def _impact(hazard: str, outage: float, assets=("A", "B")) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "asset_id": list(assets),
            "date": "2024-04-01",
            "hazard": hazard,
            "outage_probability": outage,
        }
    )


class TestPerHazardSeverityResolution:
    def test_flood_overrides_the_global_severity(self):
        cfg = LossConfig()
        restoration, repair = cfg.severity_for("flood")
        assert restoration.median_hours > cfg.restoration.median_hours
        assert repair.per_mw_usd > cfg.repair.per_mw_usd

    def test_unmapped_hazard_uses_global_severity(self):
        cfg = LossConfig()
        restoration, repair = cfg.severity_for("wind")
        assert restoration is cfg.restoration
        assert repair is cfg.repair

    def test_none_hazard_uses_global_severity(self):
        cfg = LossConfig()
        assert cfg.severity_for(None) == (cfg.restoration, cfg.repair)

    def test_partial_override_falls_back_per_field(self):
        """An override that sets only repair keeps the global restoration."""
        cfg = LossConfig(
            hazard_overrides={
                "x": HazardSeverity(repair=RepairCostModel(fixed_usd=1.0)),
            },
        )
        restoration, repair = cfg.severity_for("x")
        assert restoration is cfg.restoration
        assert repair.fixed_usd == 1.0


class TestMultiPerilAggregation:
    def test_two_perils_accumulate_more_loss_than_one(self, registry):
        """Adding a second peril must increase, never average away, risk."""
        cfg = LossConfig(n_sims=2000, seed=7)
        one = LossPipeline(cfg).run(_impact("wind", 0.05), registry)
        two = LossPipeline(cfg).run(
            pd.concat([_impact("wind", 0.05), _impact("ice", 0.05)], ignore_index=True),
            registry,
        )
        assert two.portfolio_samples.mean() > one.portfolio_samples.mean()

    def test_frequency_sums_across_perils(self, registry):
        """Reported frequency is the total across perils, not their mean."""
        cfg = LossConfig(n_sims=500, seed=7)
        one = LossPipeline(cfg).run(_impact("wind", 0.05), registry)
        two = LossPipeline(cfg).run(
            pd.concat([_impact("wind", 0.05), _impact("ice", 0.05)], ignore_index=True),
            registry,
        )
        f1 = one.asset_loss.set_index("asset_id")["expected_frequency"]
        f2 = two.asset_loss.set_index("asset_id")["expected_frequency"]
        for asset in ("A", "B"):
            assert f2[asset] == pytest.approx(2.0 * f1[asset], rel=1e-9)

    def test_severity_differs_by_peril_at_equal_frequency(self, registry):
        """Same outage probability, different hazard -> different loss.

        Flood's long restoration and replacement-scale repair must produce
        materially more loss than a hazard on the global defaults.
        """
        cfg = LossConfig(n_sims=4000, seed=11)
        wind = LossPipeline(cfg).run(_impact("wind", 0.05), registry)
        flood = LossPipeline(cfg).run(_impact("flood", 0.05), registry)
        assert flood.portfolio_samples.mean() > 2.0 * wind.portfolio_samples.mean()

    def test_assets_exposed_to_different_perils_are_both_counted(self, registry):
        """A frame where each asset sees a different hazard loses nobody."""
        impact = pd.concat(
            [
                _impact("wind", 0.05, assets=("A",)),
                _impact("flood", 0.05, assets=("B",)),
            ],
            ignore_index=True,
        )
        result = LossPipeline(LossConfig(n_sims=1000, seed=3)).run(impact, registry)
        assert set(result.asset_loss["asset_id"]) == {"A", "B"}
        assert (result.asset_loss["expected_frequency"] > 0).all()

    def test_total_frequency_is_capped(self, registry):
        """Summing many perils cannot exceed the configured annual cap."""
        cfg = LossConfig(n_sims=200, seed=5, frequency_cap_per_year=10.0)
        many = pd.concat(
            [_impact(f"h{i}", 0.9) for i in range(20)],
            ignore_index=True,
        )
        result = LossPipeline(cfg).run(many, registry)
        assert (result.asset_loss["expected_frequency"] <= 10.0 + 1e-9).all()

    def test_matrix_shape_is_preserved_for_downstream_engines(self, registry):
        """dependence/allocation consume (n_sims, n_assets) — shape must hold."""
        cfg = LossConfig(n_sims=256, seed=1)
        result = LossPipeline(cfg).run(
            pd.concat([_impact("wind", 0.05), _impact("flood", 0.05)], ignore_index=True),
            registry,
        )
        assert result.asset_samples.shape == (256, 2)
        np.testing.assert_allclose(
            result.portfolio_samples,
            result.asset_samples.sum(axis=1),
            rtol=1e-12,
        )

    def test_single_peril_frame_without_hazard_column_still_works(self, registry):
        """Backward compatibility: no hazard column -> global severity."""
        impact = _impact("wind", 0.05).drop(columns=["hazard"])
        result = LossPipeline(LossConfig(n_sims=500, seed=2)).run(impact, registry)
        assert len(result.asset_loss) == 2
        assert (result.asset_loss["aal_usd"] >= 0).all()
