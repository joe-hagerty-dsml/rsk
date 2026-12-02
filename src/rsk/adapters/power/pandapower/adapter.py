"""In-process pandapower adapter (L4c, optional extra ``sim-power``).

Builds a solvable synthetic star network from the asset registry — a slack bus
with an aggregate load and one static generator per generation asset — then
maps each day's fragility impacts onto generator availability and line ratings,
runs an AC power flow, and reports load-not-served + line loading.

pandapower is a pure-python optional dependency; the import is guarded so the
base platform installs and tests without it. Install with ``hzrd[sim-power]``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from rsk.adapters._base.adapter import SimAdapter
from rsk.adapters._base.network import AssetNetwork, build_asset_network

logger = logging.getLogger(__name__)

try:  # optional dependency
    import pandapower as pp

    _HAS_PANDAPOWER = True
except ImportError:  # pragma: no cover - exercised only without the extra
    pp = None
    _HAS_PANDAPOWER = False

# Synthetic electrical parameters for the placeholder topology.
_BASE_KV = 138.0
_R_OHM_PER_KM = 0.1
_X_OHM_PER_KM = 0.3
_C_NF_PER_KM = 10.0
_MAX_I_KA = 1.0
_FULL_OUTAGE_THRESHOLD = 0.9


def pandapower_available() -> bool:
    """True if the ``sim-power`` extra (pandapower) is importable."""
    return _HAS_PANDAPOWER


class PandapowerAdapter(SimAdapter):
    """Power-flow adapter backed by pandapower."""

    name = "pandapower"
    domain = "power"

    def __init__(self) -> None:
        super().__init__()
        if not _HAS_PANDAPOWER:
            raise ImportError(
                "PandapowerAdapter requires the 'sim-power' extra. "
                "Install with: pip install 'hazard-platform[sim-power]'"
            )
        self._net = None
        self._sgen_by_asset: dict[str, int] = {}
        self._base_max_i = _MAX_I_KA
        self._converged = False

    def build_network(
        self,
        registry: pd.DataFrame,
        xref: pd.DataFrame | None = None,
    ) -> AssetNetwork:
        """Build the synthetic star pandapower net from the registry."""
        net_view = build_asset_network(registry, domain=self.domain)
        net = pp.create_empty_network()
        slack = pp.create_bus(net, vn_kv=_BASE_KV, name="slack")
        pp.create_ext_grid(net, slack)
        pp.create_load(net, slack, p_mw=net_view.demand_mw, name="system_load")

        self._sgen_by_asset = {}
        for _, gen in net_view.generators.iterrows():
            bus = pp.create_bus(net, vn_kv=_BASE_KV)
            pp.create_line_from_parameters(
                net,
                bus,
                slack,
                length_km=1.0,
                r_ohm_per_km=_R_OHM_PER_KM,
                x_ohm_per_km=_X_OHM_PER_KM,
                c_nf_per_km=_C_NF_PER_KM,
                max_i_ka=_MAX_I_KA,
            )
            idx = pp.create_sgen(net, bus, p_mw=float(gen["capacity_mw"]))
            self._sgen_by_asset[gen["asset_id"]] = idx

        self._net = net
        return net_view

    def apply_snapshot(self, impacts: pd.DataFrame) -> None:
        """Map a day's outage/derate onto generator availability + line ratings."""
        net = self._net
        # Reset to nameplate / in-service before applying this day's impacts.
        net.line["max_i_ka"] = self._base_max_i

        gen_rows = impacts[impacts["asset_id"].isin(self._sgen_by_asset)]
        for _, row in gen_rows.iterrows():
            idx = self._sgen_by_asset[row["asset_id"]]
            outage = float(row["outage_probability"])
            derate = float(row["derate_fraction"])
            nameplate = float(
                self.network.generators.set_index("asset_id").loc[row["asset_id"], "capacity_mw"]
            )
            available_factor = (1.0 - outage) * (1.0 - derate)
            out_of_service = outage >= _FULL_OUTAGE_THRESHOLD
            net.sgen.at[idx, "in_service"] = not out_of_service
            net.sgen.at[idx, "p_mw"] = nameplate * available_factor

        # Line derate: shrink ratings by the mean line-asset derate this day.
        line_rows = impacts[~impacts["asset_id"].isin(self._sgen_by_asset)]
        if not line_rows.empty:
            mean_derate = float(line_rows["derate_fraction"].mean())
            net.line["max_i_ka"] = self._base_max_i * (1.0 - mean_derate)

    def solve(self) -> None:
        """Run the AC power flow, recording whether it converged."""
        try:
            pp.runpp(self._net)
            self._converged = True
        except Exception as exc:  # pragma: no cover - convergence guard
            logger.warning("pandapower: power flow did not converge (%s)", exc)
            self._converged = False

    def snapshot_consequence(self) -> dict:
        """Aggregate load-not-served + max line loading for the current snapshot."""
        net = self._net
        in_service = net.sgen[net.sgen["in_service"]]
        available = float(in_service["p_mw"].sum())
        demand = float(net.load["p_mw"].sum())
        lns = max(0.0, demand - available)
        fraction = (lns / demand) if demand > 0 else 0.0
        n_out = float((~net.sgen["in_service"]).sum())

        max_loading = None
        if self._converged and not net.res_line.empty:
            max_loading = float(np.nanmax(net.res_line["loading_percent"]))

        return {
            "n_outaged": n_out,
            "available_capacity_mw": available,
            "demand_mw": demand,
            "load_not_served_mw": lns,
            "service_not_served_fraction": fraction,
            "max_line_loading_pct": max_loading,
            "converged": self._converged,
        }
