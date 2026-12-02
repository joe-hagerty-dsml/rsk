"""GridStatus ISO/RTO LMP provider (optional extra ``market``).

Fetches day-ahead LMPs for an ISO over a date range and exposes them as daily
means through the :class:`LMPProvider` contract. The ``gridstatus`` import is
guarded so the base platform installs and tests without it; any fetch error
degrades gracefully to a flat default so the market pipeline never hard-fails.
"""

from __future__ import annotations

import datetime as _dt
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:  # optional dependency
    import gridstatus

    _HAS_GRIDSTATUS = True
except ImportError:  # pragma: no cover - exercised only without the extra
    gridstatus = None
    _HAS_GRIDSTATUS = False


def gridstatus_available() -> bool:
    """True if the ``market`` extra (gridstatus) is importable."""
    return _HAS_GRIDSTATUS


class GridStatusLMPProvider:
    """Daily LMPs for one ISO, fetched via gridstatus (best-effort, cached in-memory)."""

    def __init__(
        self,
        iso: str,
        start: _dt.date,
        end: _dt.date,
        *,
        market: str = "DAY_AHEAD_HOURLY",
        default_usd_mwh: float = 40.0,
    ) -> None:
        if not _HAS_GRIDSTATUS:
            raise ImportError(
                "GridStatusLMPProvider requires the 'market' extra. "
                "Install with: pip install 'hazard-platform[market]'"
            )
        self.default = float(default_usd_mwh)
        self._daily = self._fetch_daily(iso, start, end, market)

    def _fetch_daily(
        self,
        iso: str,
        start: _dt.date,
        end: _dt.date,
        market: str,
    ) -> dict:
        try:
            iso_obj = gridstatus.get_iso(iso)
            df = iso_obj.get_lmp(start=start, end=end, market=market)
            df = df.copy()
            df["date"] = pd.to_datetime(df["Time"]).dt.date
            return df.groupby("date")["LMP"].mean().to_dict()
        except Exception as exc:  # pragma: no cover - network/api guard
            logger.warning("gridstatus: LMP fetch failed (%s); using default", exc)
            return {}

    def daily_lmp(self, dates: pd.Series) -> np.ndarray:
        """Map each date to its fetched daily-mean LMP, else the default."""
        return np.array(
            [float(self._daily.get(d, self.default)) for d in dates],
            dtype=np.float64,
        )
