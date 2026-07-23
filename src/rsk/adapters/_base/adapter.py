"""SimAdapter ABC + orchestration (L4c).

Every simulator adapter implements the same four-method contract against the
sim-agnostic :class:`AssetNetwork`, and the base :meth:`SimAdapter.run` drives
the per-day snapshot loop and stamps the canonical envelope onto the resulting
``impact.network_consequence`` table.

This contract is fully exercised by :class:`MockSimAdapter` (no real simulator
imported), so the base behaviour is testable with zero optional dependencies.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from abc import ABC, abstractmethod

import pandas as pd

from rsk.adapters._base.network import AssetNetwork
from rsk.adapters.schemas import NETWORK_CONSEQUENCE_SCHEMA

logger = logging.getLogger(__name__)

_CANONICAL_CRS = "EPSG:4326"


def _consequence_columns() -> list[str]:
    return [f.name for f in NETWORK_CONSEQUENCE_SCHEMA.fields]


class SimAdapter(ABC):
    """Common contract for every power/gas simulator adapter.

    Lifecycle (driven by :meth:`run`): ``build_network`` once, then per day
    ``apply_snapshot`` -> ``solve`` -> ``snapshot_consequence``.
    """

    #: ``"power"`` or ``"gas"``.
    domain: str = "power"
    #: Short solver slug recorded in the output (e.g. ``"pandapower"``).
    name: str = "abstract"
    #: Engine semver recorded in the envelope.
    model_version: str = "0.1.0"

    def __init__(self) -> None:
        self.network: AssetNetwork | None = None

    # -- contract ----------------------------------------------------------
    @abstractmethod
    def build_network(
        self, registry: pd.DataFrame, xref: pd.DataFrame | None = None,
    ) -> AssetNetwork:
        """Build the sim model from the asset registry; return the AssetNetwork."""

    @abstractmethod
    def apply_snapshot(self, impacts: pd.DataFrame) -> None:
        """Apply one day's per-asset impact rows to the live sim model."""

    @abstractmethod
    def solve(self) -> None:
        """Solve the current snapshot (power/gas flow), if applicable."""

    @abstractmethod
    def snapshot_consequence(self) -> dict:
        """Return scalar network metrics for the current snapshot.

        Keys should include ``available_capacity_mw``, ``demand_mw``,
        ``load_not_served_mw``, ``load_not_served_fraction``,
        ``max_line_loading_pct`` (or None), ``n_outaged``, and ``converged``.
        """

    # -- orchestration -----------------------------------------------------
    def run(
        self,
        registry: pd.DataFrame,
        impact_df: pd.DataFrame,
        *,
        xref: pd.DataFrame | None = None,
        hazard: str | None = None,
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build the network, then produce one consequence row per date.

        Args:
            registry: ``asset_registry``.
            impact_df: ``impact.asset_impact`` rows (per asset per day).
            xref: Optional ``asset_h3_xref`` (unused by aggregate adapters).
            hazard: Hazard label stamped on the output; inferred from
                ``impact_df['hazard']`` when omitted.
            date_col: Per-day column in ``impact_df``.

        Returns:
            An ``impact.network_consequence`` frame (one row per date).
        """
        if impact_df.empty:
            return self._empty()
        if hazard is None and "hazard" in impact_df.columns:
            hazard = str(impact_df["hazard"].iloc[0])

        self.network = self.build_network(registry, xref)
        rows: list[dict] = []
        for date, day in impact_df.groupby(date_col):
            self.apply_snapshot(day)
            self.solve()
            metrics = self.snapshot_consequence()
            metrics[date_col] = date
            rows.append(metrics)

        return self._finalize(pd.DataFrame(rows), hazard=hazard or "unknown")

    # -- helpers -----------------------------------------------------------
    def _finalize(self, df: pd.DataFrame, *, hazard: str) -> pd.DataFrame:
        df = df.copy()
        df["hazard"] = hazard
        df["domain"] = self.domain
        df["solver"] = self.name
        df["network_confidence"] = (
            self.network.confidence if self.network is not None else None
        )
        df["canonical_crs"] = _CANONICAL_CRS
        df["source"] = self.name
        df["quality_flag"] = "ok"
        df["model_version"] = self.model_version
        df["config_version"] = self._config_version()
        df["run_id"] = uuid.uuid4().hex
        df["processing_timestamp"] = pd.Timestamp.now("UTC")
        for col in _consequence_columns():
            if col not in df.columns:
                df[col] = None
        logger.info("%s[%s]: %d snapshots", self.name, hazard, len(df))
        return df[_consequence_columns()].reset_index(drop=True)

    def _empty(self) -> pd.DataFrame:
        return pd.DataFrame(columns=_consequence_columns())

    def _config_version(self) -> str:
        payload = f"{self.name}:{self.model_version}:{self.domain}"
        return hashlib.sha1(payload.encode()).hexdigest()[:12]
