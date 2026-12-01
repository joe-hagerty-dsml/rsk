"""Deterministic mock adapter — exercises the SimAdapter contract with no sim.

:class:`MockSimAdapter` implements the full four-method contract using simple
capacity accounting, so the base orchestration, the ``AssetNetwork`` builder,
and the consequence envelope can all be unit-tested without installing any
real simulator. It also serves as the reference "federate" stand-in for the
Phase-5 HELICS work.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rsk.adapters._base.adapter import SimAdapter
from rsk.adapters._base.network import AssetNetwork, build_asset_network


class MockSimAdapter(SimAdapter):
    """Capacity-accounting adapter with deterministic, sim-free consequences."""

    name = "mock"
    domain = "power"

    def build_network(
        self, registry: pd.DataFrame, xref: pd.DataFrame | None = None,
    ) -> AssetNetwork:
        net = build_asset_network(registry, domain=self.domain)
        self._capacity = dict(
            zip(net.generators["asset_id"], net.generators["capacity_mw"], strict=False)
        )
        self._snapshot: pd.DataFrame | None = None
        return net

    def apply_snapshot(self, impacts: pd.DataFrame) -> None:
        self._snapshot = impacts

    def solve(self) -> None:  # no flow solve for the mock
        return None

    def snapshot_consequence(self) -> dict:
        impacts = self._snapshot
        assert impacts is not None and self.network is not None

        cap = impacts["asset_id"].map(self._capacity).to_numpy(dtype=np.float64)
        cap = np.nan_to_num(cap, nan=0.0)
        outage = impacts["outage_probability"].to_numpy(dtype=np.float64)
        derate = impacts["derate_fraction"].to_numpy(dtype=np.float64)

        available = float(np.sum(cap * (1.0 - outage) * (1.0 - derate)))
        demand = float(self.network.demand_mw)
        lns = max(0.0, demand - available)
        fraction = (lns / demand) if demand > 0 else 0.0
        # A deterministic loading proxy in lieu of a real flow solve.
        loading = (100.0 * demand / available) if available > 0 else None

        return {
            "n_outaged": float(np.sum(outage)),
            "available_capacity_mw": available,
            "demand_mw": demand,
            "load_not_served_mw": lns,
            "service_not_served_fraction": fraction,
            "max_line_loading_pct": loading,
            "converged": True,
        }


# Alias for the Phase-5 co-simulation vocabulary.
MockFederate = MockSimAdapter
