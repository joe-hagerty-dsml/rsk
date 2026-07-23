"""Unit tests for the reliability engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsk.reliability import ReliabilityConfig, ReliabilityPipeline
from rsk.reliability import kernels
from rsk.reliability.schemas import DAILY_SCHEMA, SUMMARY_SCHEMA


class TestKernels:
    def test_unserved_energy(self):
        e = kernels.unserved_energy_mwh(np.array([100.0, 0.0]), 24.0)
        assert e[0] == 2400.0 and e[1] == 0.0

    def test_negative_clipped(self):
        assert kernels.unserved_energy_mwh(np.array([-5.0]), 24.0)[0] == 0.0

    def test_cost(self):
        c = kernels.reliability_cost(np.array([2400.0]), 9000.0)
        assert c[0] == pytest.approx(2400.0 * 9000.0)


@pytest.fixture
def consequence():
    return pd.DataFrame({
        "date": ["2020-12-01", "2020-12-02"],
        "hazard": ["wind", "wind"],
        "load_not_served_mw": [800.0, 0.0],
    })


class TestReliabilityPipeline:
    def test_schemas(self, consequence):
        out = ReliabilityPipeline().run(consequence)
        assert list(out.daily.columns) == [f.name for f in DAILY_SCHEMA.fields]
        assert list(out.summary.columns) == [f.name for f in SUMMARY_SCHEMA.fields]

    def test_cost_math(self, consequence):
        # 800 MW × 24 h × $9000/MWh = $172.8M
        out = ReliabilityPipeline(ReliabilityConfig(voll_usd_mwh=9000.0)).run(consequence)
        assert out.values["total_unserved_mwh"] == pytest.approx(19_200.0)
        assert out.values["reliability_cost_usd"] == pytest.approx(172_800_000.0)
        assert out.values["worst_day_lns_mw"] == 800.0

    def test_voll_scales_cost(self, consequence):
        lo = ReliabilityPipeline(ReliabilityConfig(voll_usd_mwh=1000.0)).run(consequence)
        hi = ReliabilityPipeline(ReliabilityConfig(voll_usd_mwh=9000.0)).run(consequence)
        assert hi.values["reliability_cost_usd"] == pytest.approx(
            9 * lo.values["reliability_cost_usd"])

    def test_empty(self):
        out = ReliabilityPipeline().run(pd.DataFrame(columns=["load_not_served_mw"]))
        assert out.daily.empty and out.values == {}
