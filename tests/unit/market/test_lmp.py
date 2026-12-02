"""Unit tests for LMP providers."""

from __future__ import annotations

import pandas as pd

from rsk.market.lmp import ConstantLMPProvider, FrameLMPProvider


class TestConstantLMP:
    def test_flat_series(self):
        p = ConstantLMPProvider(40.0)
        out = p.daily_lmp(pd.Series(["2020-01-01", "2020-01-02"]))
        assert list(out) == [40.0, 40.0]


class TestFrameLMP:
    def test_join_and_default_fallback(self):
        frame = pd.DataFrame(
            {
                "date": ["2020-01-01"],
                "lmp_usd_mwh": [100.0],
            }
        )
        p = FrameLMPProvider(frame, default_usd_mwh=40.0)
        out = p.daily_lmp(pd.Series(["2020-01-01", "2020-01-02"]))
        assert out[0] == 100.0  # joined
        assert out[1] == 40.0  # gap -> default
