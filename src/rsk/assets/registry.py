"""Asset registry helpers — the substrate value of Phase 1.

:func:`inherit_hazard` is the single weighted join that makes assets inherit
hazard indices from the cells they occupy. It is structurally identical to
``state_runner._join_met_to_hex``: join the asset<->cell crosswalk to a gold
hazard table on the canonical cell column, then aggregate per asset per day.

:func:`load_assets_for_domain` is a thin convenience that runs the registry
pipeline for a bounding box and returns the two registry frames.
"""

from __future__ import annotations

import pandas as pd

from rsk.assets.config import CANONICAL_CELL_COL, AssetRegistryConfig


def inherit_hazard(
    gold: pd.DataFrame,
    xref: pd.DataFrame,
    *,
    hazard_col: str,
    out_col: str | None = None,
    cell_col: str = CANONICAL_CELL_COL,
    date_col: str = "date",
) -> pd.DataFrame:
    """Blend a gold hazard table onto assets via the cell crosswalk.

    For each ``(asset_id, date)`` the inherited index is the coverage-weighted
    mean of the hazard index over the cells the asset occupies::

        asset_index = sum(weight * cell_index) / sum(weight)

    Weights are renormalized over the cells actually present in ``gold`` (an
    asset partly outside the modeled grid inherits from the covered fraction),
    and ``coverage`` reports the share of the asset's weight that was matched.

    Args:
        gold: A gold hazard table with ``cell_col``, ``date_col`` and ``hazard_col``.
        xref: ``asset_h3_xref`` with ``asset_id``, ``cell_col`` and ``weight``.
        hazard_col: The per-cell hazard-index column in ``gold``.
        out_col: Output column name; defaults to ``f"asset_{hazard_col}"``.
        cell_col: Canonical fine-cell join column.
        date_col: Per-day column in ``gold``.

    Returns:
        One row per ``(asset_id, date)`` with the inherited index, ``coverage``,
        and ``n_cells`` (number of matched cells).
    """
    out_col = out_col or f"asset_{hazard_col}"
    cols = [cell_col, date_col, hazard_col]
    missing = [c for c in cols if c not in gold.columns]
    if missing:
        raise KeyError(f"gold is missing columns {missing}")

    joined = xref[["asset_id", cell_col, "weight"]].merge(
        gold[cols], on=cell_col, how="inner",
    )
    if joined.empty:
        return pd.DataFrame(
            columns=["asset_id", date_col, out_col, "coverage", "n_cells"]
        )

    joined["_wx"] = joined["weight"] * joined[hazard_col]
    grouped = joined.groupby(["asset_id", date_col], as_index=False).agg(
        _sum_wx=("_wx", "sum"),
        _sum_w=("weight", "sum"),
        n_cells=(cell_col, "nunique"),
    )
    grouped[out_col] = grouped["_sum_wx"] / grouped["_sum_w"]

    # coverage = matched weight / total asset weight (xref weights sum to 1.0).
    total_w = xref.groupby("asset_id")["weight"].sum().rename("_total_w")
    grouped = grouped.merge(total_w, on="asset_id", how="left")
    grouped["coverage"] = (grouped["_sum_w"] / grouped["_total_w"]).clip(upper=1.0)

    return grouped[["asset_id", date_col, out_col, "coverage", "n_cells"]]


def load_assets_for_domain(
    *,
    bbox,
    config: AssetRegistryConfig | None = None,
    cache=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the registry pipeline for a bounding box.

    Returns ``(asset_registry, asset_h3_xref)``. Imports the pipeline lazily to
    keep this module dependency-light for the pure ``inherit_hazard`` path.
    """
    from rsk.assets.pipeline import AssetRegistryPipeline

    pipeline = AssetRegistryPipeline(config=config)
    tables = pipeline.run(bbox=bbox, cache=cache)
    return tables["asset_registry"], tables["asset_h3_xref"]
