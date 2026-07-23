"""Unit tests for fragility curve resolution and config validation."""

from __future__ import annotations

import pytest

from rsk.fragility.config import (
    FragilityConfig,
    ImpactFunctions,
    PiecewiseCurve,
)


class TestResolve:
    def test_exact_override_wins(self):
        cfg = FragilityConfig()
        f = cfg.resolve("wind", "transmission", "overhead_line", "EHV")
        assert f.fragility.median == 0.5  # from the seed override

    def test_wildcard_voltage_class(self):
        cfg = FragilityConfig()
        # subtype matches but voltage_class differs -> still hits the |* override
        f = cfg.resolve("wind", "transmission", "overhead_line", "MV")
        assert f.fragility.median == 0.5

    def test_asset_type_wildcard_fallback(self):
        cfg = FragilityConfig()
        f = cfg.resolve("wind", "generation", "power_plant", None)
        assert f.fragility.median == 0.7  # wind|generation|*|*

    def test_unknown_falls_back_to_default(self):
        cfg = FragilityConfig()
        f = cfg.resolve("drought", "soil", None, None)
        assert f.fragility.median == cfg.default.fragility.median == 0.6

    def test_none_attributes_resolve_default(self):
        cfg = FragilityConfig()
        f = cfg.resolve("thermal", None, None, None)
        assert f is cfg.default or f.fragility.median == 0.6


class TestValidation:
    def test_piecewise_requires_two_points(self):
        with pytest.raises(ValueError):
            PiecewiseCurve(breakpoints=[(0.0, 0.0)])

    def test_piecewise_must_be_sorted(self):
        with pytest.raises(ValueError):
            PiecewiseCurve(breakpoints=[(1.0, 0.5), (0.0, 0.0)])

    def test_impact_functions_defaults(self):
        funcs = ImpactFunctions()
        assert funcs.fragility.median == 0.6
        assert funcs.derate.xs[0] == 0.0
