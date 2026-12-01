"""Analytic gas-flow adapter (L4c, always available — no external simulator).

The gas-domain counterpart to the power mock adapter: a capacity/throughput
accounting model that needs no optional dependency, so gas assets (terminals,
LNG, pipelines) get a network consequence in the base environment. A real
pandapipes flow solve is the optional ``sim-gas`` upgrade (future), mirroring
how pandapower upgrades the power mock.

Source outages reduce deliverable supply; pipeline flow-reductions throttle the
network's delivery capacity. Outputs use the gas fields of
``impact.network_consequence`` plus the cross-domain
``service_not_served_fraction``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rsk.adapters._base.adapter import SimAdapter
from rsk.adapters._base.network import AssetNetwork, build_asset_network


class GasFlowAdapter(SimAdapter):
    """Analytic gas throughput-not-served model (no external simulator)."""

    name = "gas_analytic"
    domain = "gas"

    def build_network(
        self, registry: pd.DataFrame, xref: pd.DataFrame | None = None,
    ) -> AssetNetwork:
        """Build the gas supply/pipe view from gas-domain assets."""
        net = build_asset_network(registry, domain=self.domain)
        self._supply_cap = dict(
            zip(net.generators["asset_id"], net.generators["capacity_mw"], strict=False)
        )
        self._pipe_ids = set(net.lines["asset_id"])
        self._snapshot: pd.DataFrame | None = None
        return net

    def apply_snapshot(self, impacts: pd.DataFrame) -> None:
        """Store the day's per-asset impacts for accounting."""
        self._snapshot = impacts

    def solve(self) -> None:  # analytic — no iterative flow solve
        """No-op: the analytic model has a closed-form consequence."""
        return

    def snapshot_consequence(self) -> dict:
        """Throughput-not-served from source outages + pipeline flow reduction."""
        impacts = self._snapshot
        assert impacts is not None and self.network is not None

        # Supply side: terminals / LNG knocked down by outage probability.
        supply_rows = impacts[impacts["asset_id"].isin(self._supply_cap)]
        cap = supply_rows["asset_id"].map(self._supply_cap).to_numpy(dtype=np.float64)
        cap = np.nan_to_num(cap, nan=0.0)
        supply_outage = supply_rows["outage_probability"].to_numpy(dtype=np.float64)
        available_supply = float(np.sum(cap * (1.0 - supply_outage)))

        # Network side: mean pipeline flow reduction throttles delivery.
        pipe_rows = impacts[impacts["asset_id"].isin(self._pipe_ids)]
        mean_flow_reduction = (
            float(pipe_rows["flow_reduction"].mean()) if not pipe_rows.empty else 0.0
        )
        deliverable = available_supply * (1.0 - mean_flow_reduction)

        demand = float(self.network.demand_mw)  # generic supply units (MMcf/d)
        tns = max(0.0, demand - deliverable)
        fraction = (tns / demand) if demand > 0 else 0.0
        # Synthetic pressure proxy: full service -> 1.0, total loss -> 0.0.
        min_pressure_ratio = float(np.clip(1.0 - fraction, 0.0, 1.0))
        n_out = float(np.sum(supply_outage >= 0.9))

        return {
            "n_outaged": n_out,
            "available_throughput_mmcfd": deliverable,
            "demand_mmcfd": demand,
            "throughput_not_served_mmcfd": tns,
            "min_pressure_ratio": min_pressure_ratio,
            "service_not_served_fraction": fraction,
            "converged": True,
        }
