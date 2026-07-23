"""Energy-asset registry (L4a).

Ingests power/gas/DER/BESS assets from open data, snaps them onto the
canonical H3 grid, and lets each asset inherit the hazard indices of the
cells it occupies via :func:`inherit_hazard`.

Importing this package registers the ``assets.*`` schemas in the central
registry (side effect of importing :mod:`.contracts`).
"""

from __future__ import annotations

from rsk.assets import contracts  # noqa: F401  (registers schemas)
from rsk.assets.config import AssetRegistryConfig
from rsk.assets.pipeline import AssetRegistryPipeline
from rsk.assets.registry import inherit_hazard, load_assets_for_domain
from rsk.assets.snapping import (
    snap_geometry,
    snap_line,
    snap_point,
    snap_polygon,
)

__all__ = [
    "AssetRegistryConfig",
    "AssetRegistryPipeline",
    "inherit_hazard",
    "load_assets_for_domain",
    "snap_geometry",
    "snap_line",
    "snap_point",
    "snap_polygon",
]
