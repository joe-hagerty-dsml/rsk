"""Geographic views of risk, rendered through ``plat``.

The Plotly maps in :mod:`rsk.viz.exposure` are already GPU-backed, so this
module is not a replacement for them. It adds the view they do not provide:
**where the tail risk is**.

A portfolio TVaR is a single number, and an Euler allocation turns it into a
per-asset contribution. Ranked as a bar chart that tells you *which* assets
carry the tail; drawn on a map it tells you *where*, which is the form the
question "what do we harden first" is actually asked in.

The hazard overlay closes the loop with ``hzrd``: the same H3 cells that
produced the fragility inputs can sit underneath the contributions they caused.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

logger = logging.getLogger(__name__)

try:
    import plat

    HAVE_PLAT = True
except ImportError:  # pragma: no cover
    HAVE_PLAT = False


def plat_available() -> bool:
    """Whether GPU-rendered risk maps can be drawn in this environment."""
    return HAVE_PLAT


def _require_plat() -> None:
    if not HAVE_PLAT:  # pragma: no cover
        raise ImportError(
            "Geographic risk maps require plat: pip install 'rsk[maps]'. "
            "The Plotly maps in rsk.viz.exposure need no extra dependency."
        )


def contribution_map(
    registry: pd.DataFrame,
    contributions: np.ndarray,
    *,
    asset_ids: np.ndarray | None = None,
    alpha: float = 0.99,
    title: str | None = None,
    mode: str = "light",
    renderer: str = "auto",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    id_col: str = "asset_id",
    top_n: int | None = None,
    save_path: Path | str | None = None,
) -> Any:
    """Map per-asset contributions to tail risk.

    Contributions come from :func:`rsk.allocation.kernels.euler_tvar_allocation`
    and sum exactly to the portfolio measure, so the map is an exact
    decomposition rather than an indicative one.

    Marker **area** carries magnitude - doubling a contribution doubles the ink
    rather than quadrupling it - and the color ramp carries it a second time,
    because a size difference alone is hard to read across a sparse map.

    Parameters
    ----------
    top_n:
        Draw only the largest contributors. Useful when a long tail of
        near-zero assets would otherwise obscure the handful that matter.
    """
    _require_plat()
    contributions = np.asarray(contributions, dtype=float)

    for column in (lat_col, lon_col):
        if column not in registry.columns:
            raise KeyError(f"registry is missing {column!r}; columns are {list(registry.columns)[:12]}")

    frame = registry
    if asset_ids is not None:
        if id_col not in registry.columns:
            raise KeyError(f"registry is missing {id_col!r}, needed to align asset_ids")
        order = {str(a): i for i, a in enumerate(asset_ids)}
        keep = frame[id_col].astype(str).isin(order)
        frame = frame[keep]
        idx = frame[id_col].astype(str).map(order).to_numpy()
        values = contributions[idx]
    else:
        if len(contributions) != len(frame):
            raise ValueError(
                f"{len(contributions)} contributions against {len(frame)} registry rows; "
                "pass asset_ids to align them explicitly"
            )
        values = contributions

    if top_n is not None and top_n < len(values):
        keep = np.argsort(values)[::-1][:top_n]
        frame = frame.iloc[keep]
        values = values[keep]

    total = float(values.sum())
    share = total / float(contributions.sum()) if contributions.sum() else 0.0

    points = plat.PointLayer(
        name=f"Contribution to {alpha:.0%} TVaR",
        frame=plat.PointFrame(
            lon=frame[lon_col].to_numpy(dtype=float),
            lat=frame[lat_col].to_numpy(dtype=float),
            values=values,
        ),
        scale=plat.sequential((float(values.min()), float(values.max())), mode=mode),
        radius_m=1500.0,
        radius_by_value=True,
        color=plat.categorical(7, mode=mode),
    )

    m = plat.Map(
        title=title or f"Tail risk contribution ({alpha:.0%} TVaR)",
        subtitle=(
            f"{len(values):,} assets · ${total:,.0f} of the measure"
            + (f" ({share:.0%} of total)" if top_n is not None else "")
        ),
        mode=mode,
        renderer=renderer,
    ).add(points)

    if save_path is not None:
        written = m.save(save_path)
        logger.info("Saved contribution map to %s", written)
    return m


def hazard_exposure_map(
    hazard: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    value_col: str = "hazard_index",
    cell_col: str = "h3_index_res9",
    contributions: np.ndarray | None = None,
    title: str = "Hazard and exposure",
    unit: str = "index",
    mode: str = "light",
    renderer: str = "auto",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    save_path: Path | str | None = None,
) -> Any:
    """Hazard cells underneath the assets exposed to them.

    This is the join that the two libraries exist to make: ``hzrd`` produces the
    hexes, ``rsk`` produces the consequence, and the only way to sanity-check
    the fragility assumptions is to see them together. An asset carrying a large
    contribution in a low-hazard cell is either mis-snapped or genuinely
    fragile, and the map is where that distinction becomes visible.
    """
    _require_plat()
    if cell_col not in hazard.columns:
        raise KeyError(f"hazard frame is missing {cell_col!r}")
    if value_col not in hazard.columns:
        raise KeyError(f"hazard frame is missing {value_col!r}")

    cells = hazard[[cell_col, value_col]].dropna()
    if cells.empty:
        raise ValueError(f"no finite values in {value_col!r}")

    hex_layer = plat.HexLayer(
        name=value_col.replace("_", " ").title(),
        frame=plat.HexFrame(
            np.asarray(cells[cell_col].astype(str).to_numpy(), dtype=object),
            cells[value_col].to_numpy(dtype=float),
        ),
        opacity=0.72,
    )

    m = plat.Map(
        title=title,
        subtitle=f"{len(cells):,} cells · {len(registry):,} assets",
        mode=mode,
        renderer=renderer,
    ).add(hex_layer, legend=unit)

    m.add(
        plat.PointLayer(
            name="Assets" if contributions is None else "Tail contribution",
            frame=plat.PointFrame(
                lon=registry[lon_col].to_numpy(dtype=float),
                lat=registry[lat_col].to_numpy(dtype=float),
                values=None if contributions is None else np.asarray(contributions, float),
            ),
            color=plat.categorical(7, mode=mode),
            radius_m=800.0,
            radius_by_value=contributions is not None,
        )
    )

    if save_path is not None:
        m.save(save_path)
    return m
