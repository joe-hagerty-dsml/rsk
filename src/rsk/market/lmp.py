"""Locational-marginal-price providers.

The market pipeline asks a provider for a daily LMP series aligned to the
impact frame's dates. The default :class:`ConstantLMPProvider` keeps the
pipeline fully offline; :class:`FrameLMPProvider` joins a supplied series; the
optional GridStatus provider (``market`` extra) fetches real ISO LMPs.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd


@runtime_checkable
class LMPProvider(Protocol):
    """Returns a per-row daily LMP ($/MWh) aligned to ``dates``."""

    def daily_lmp(self, dates: pd.Series) -> np.ndarray:  # pragma: no cover - protocol
        """Return a float LMP array aligned 1:1 with ``dates``."""
        ...


class ConstantLMPProvider:
    """A flat LMP for every date — the offline default."""

    def __init__(self, value_usd_mwh: float) -> None:
        self.value = float(value_usd_mwh)

    def daily_lmp(self, dates: pd.Series) -> np.ndarray:
        """Return the flat LMP broadcast to every row."""
        return np.full(len(dates), self.value, dtype=np.float64)


class FrameLMPProvider:
    """Join a supplied ``(date, lmp)`` series; fall back to a default for gaps."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        date_col: str = "date",
        lmp_col: str = "lmp_usd_mwh",
        default_usd_mwh: float = 40.0,
    ) -> None:
        self._lookup = (
            frame[[date_col, lmp_col]]
            .dropna()
            .set_index(date_col)[lmp_col]
            .to_dict()
        )
        self.default = float(default_usd_mwh)

    def daily_lmp(self, dates: pd.Series) -> np.ndarray:
        """Look up each date's LMP, falling back to the default for gaps."""
        return np.array(
            [float(self._lookup.get(d, self.default)) for d in dates],
            dtype=np.float64,
        )
