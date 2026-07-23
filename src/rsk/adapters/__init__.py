"""Simulator adapters (L4c).

Bridges hzrd asset impacts to open-source power/gas simulators behind a single
:class:`SimAdapter` contract. Every real simulator is an optional extra
(``sim-power`` / ``sim-gas`` / ...), import-guarded — the base platform and the
mock adapter install and test with zero simulators present.

Importing this package registers the ``impact.network_consequence`` schema.
"""

from __future__ import annotations

from rsk.adapters import contracts  # noqa: F401  (registers schemas)
from rsk.adapters._base import (
    AssetNetwork,
    MockFederate,
    MockSimAdapter,
    SimAdapter,
    build_asset_network,
)
from rsk.adapters.gas import GasFlowAdapter

__all__ = [
    "AssetNetwork",
    "GasFlowAdapter",
    "MockFederate",
    "MockSimAdapter",
    "SimAdapter",
    "build_asset_network",
]
