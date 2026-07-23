"""Simulator-agnostic network intermediate (L4c).

:class:`AssetNetwork` is the decoupling layer between the hzrd asset registry
and any one simulator's data model. It carries the minimal electrical/topology
view derivable from open data — generators, lines, substations, and a synthetic
aggregate demand — plus a ``confidence`` that is deliberately low because open
data lacks impedances and full connectivity (the plan's flagged risk).

:func:`build_asset_network` is the single builder both the mock and pandapower
adapters consume, so topology heuristics live in exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

#: Default nameplate (MW) for a generation asset missing capacity in open data.
DEFAULT_GEN_MW = 50.0
#: Default throughput (MMcf/d) for a gas supply asset missing capacity.
DEFAULT_GAS_MMCFD = 100.0
#: Synthetic system demand as a fraction of total supply capacity.
DEFAULT_LOAD_FACTOR = 0.6
#: Reconstruction confidence — low: synthetic impedances + partial topology.
SYNTHETIC_NETWORK_CONFIDENCE = 0.3

#: Supply-side asset types + capacity column per domain. Generators are the
#: power supply; terminals/LNG are the gas supply.
_DOMAIN_SUPPLY = {
    "power": (("generation",), "capacity_mw", DEFAULT_GEN_MW, "mw"),
    "gas": (("terminal", "lng"), "capacity_mmcfd", DEFAULT_GAS_MMCFD, "mmcfd"),
}


@dataclass
class AssetNetwork:
    """A sim-agnostic view of the asset network for one domain.

    Attributes:
        domain: ``"power"`` or ``"gas"``.
        generators: ``asset_id``, ``capacity_mw`` (one row per generation asset).
        lines: ``asset_id``, ``length_km`` (one row per line asset).
        n_substations: Count of substation/point hub assets.
        demand_mw: Synthetic aggregate system demand.
        confidence: Topology-reconstruction confidence in ``[0, 1]``.
    """

    domain: str
    generators: pd.DataFrame
    lines: pd.DataFrame
    n_substations: int = 0
    demand_mw: float = 0.0
    confidence: float = SYNTHETIC_NETWORK_CONFIDENCE
    meta: dict = field(default_factory=dict)

    @property
    def total_capacity_mw(self) -> float:
        """Total nameplate generation capacity."""
        if self.generators.empty:
            return 0.0
        return float(self.generators["capacity_mw"].sum())


def build_asset_network(
    registry: pd.DataFrame,
    *,
    domain: str = "power",
    load_factor: float = DEFAULT_LOAD_FACTOR,
    default_supply: float | None = None,
) -> AssetNetwork:
    """Derive an :class:`AssetNetwork` from the asset registry.

    Selects the ``domain``'s assets and fills missing supply capacity with the
    domain default. ``generators`` holds the supply nodes (power generation, or
    gas terminals/LNG); its ``capacity_mw`` column carries the generic supply
    capacity in the domain's units (MW for power, MMcf/d for gas — see
    ``meta['capacity_units']``). Demand is ``load_factor`` times total supply.
    """
    supply_types, cap_col, default_cap, units = _DOMAIN_SUPPLY.get(
        domain, _DOMAIN_SUPPLY["power"]
    )
    if default_supply is not None:
        default_cap = default_supply

    reg = registry[registry["domain"] == domain] if "domain" in registry.columns else registry

    supply = reg[reg["asset_type"].isin(supply_types)].copy()
    if cap_col in supply.columns:
        cap = pd.to_numeric(supply[cap_col], errors="coerce").fillna(default_cap)
    else:
        cap = pd.Series([default_cap] * len(supply), index=supply.index)
    supply["capacity_mw"] = cap  # generic supply-capacity column
    generators = supply[["asset_id", "capacity_mw"]].reset_index(drop=True)

    lines = reg[reg["geometry_type"] == "line"].copy()
    lines["length_km"] = 1.0  # open data lacks per-segment length; placeholder
    line_df = lines[["asset_id", "length_km"]].reset_index(drop=True)

    n_subs = int((reg["asset_subtype"] == "substation").sum())
    total_cap = float(generators["capacity_mw"].sum()) if not generators.empty else 0.0
    demand = load_factor * total_cap

    return AssetNetwork(
        domain=domain,
        generators=generators,
        lines=line_df,
        n_substations=n_subs,
        demand_mw=demand,
        meta={"load_factor": load_factor, "capacity_units": units},
    )
