"""Interactive Plotly dashboard for the L4 energy-asset stack.

Companion to :mod:`hazard_platform.viz.interactive` (per-cell hazards). These
functions visualize the *asset*-level outputs of the energy-asset capability
and compose them into a styled, multi-panel HTML report:

- :func:`infrastructure_map` — transmission lines drawn as lines + generation
  as capacity-sized markers, colored by an impact metric on a basemap.
- :func:`risk_by_type` / :func:`risk_by_hazard` — economic-exposure breakdowns.
- :func:`top_assets_table` — the highest-exposure assets with their attributes.
- :func:`consequence_time_series` — network load/throughput-not-served over time.
- :func:`exposure_report_html` — a KPI header + all panels in one file.

``asset_impact_map`` and ``dollar_risk_ranking`` are kept as thin wrappers for
backward compatibility. Every figure function returns a
:class:`plotly.graph_objects.Figure`.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from shapely import wkt as _wkt

from hazard_platform.viz.interactive import _default_center, figure_to_html

_MAP_STYLE = "carto-positron"
_TEMPLATE = "plotly_white"
_RISK_SCALE = "YlOrRd"
_LINE_COLOR = "#3b6fb0"


# --------------------------------------------------------------------------
# Aggregation helpers
# --------------------------------------------------------------------------
def _mean_metric_by_asset(impact: pd.DataFrame | None, metric: str) -> pd.Series:
    if impact is None or impact.empty or metric not in impact.columns:
        return pd.Series(dtype=float)
    return impact.groupby("asset_id")[metric].mean()


def _total_risk_by_asset(exposure: pd.DataFrame | None) -> pd.Series:
    if exposure is None or exposure.empty:
        return pd.Series(dtype=float)
    return exposure.groupby("asset_id")["dollar_risk"].sum()


def compute_kpis(
    registry: pd.DataFrame,
    impact: pd.DataFrame | None = None,
    exposure: pd.DataFrame | None = None,
    consequence: pd.DataFrame | None = None,
    *,
    outage_threshold: float = 0.5,
) -> dict[str, str]:
    """Return formatted headline KPIs for the dashboard header."""
    n_assets = len(registry)
    n_lines = (
        int((registry.get("asset_subtype") == "overhead_line").sum()) if "asset_subtype" in registry else 0
    )
    n_gen = int((registry.get("asset_type") == "generation").sum()) if "asset_type" in registry else 0

    mean_outage = _mean_metric_by_asset(impact, "outage_probability")
    # "At risk" = ever exposed above the threshold (peak), not the diluted mean.
    if impact is not None and not impact.empty and "outage_probability" in impact:
        peak_outage = impact.groupby("asset_id")["outage_probability"].max()
        n_at_risk = int((peak_outage >= outage_threshold).sum())
    else:
        n_at_risk = 0
    avg_outage = float(mean_outage.mean()) if not mean_outage.empty else 0.0

    total_risk = float(exposure["dollar_risk"].sum()) if exposure is not None and not exposure.empty else 0.0
    peak_lns = 0.0
    if consequence is not None and not consequence.empty and "load_not_served_mw" in consequence:
        peak_lns = float(consequence["load_not_served_mw"].max(skipna=True) or 0.0)

    return {
        "Total $ at risk": f"${total_risk:,.0f}",
        "Assets": f"{n_assets:,}",
        f"At risk (Pₒᵤₜₐᵍₑ≥{outage_threshold:g})": f"{n_at_risk:,}",
        "Transmission lines": f"{n_lines:,}",
        "Power plants": f"{n_gen:,}",
        "Peak load-not-served": f"{peak_lns:,.0f} MW",
        "Mean outage prob": f"{avg_outage:.2f}",
    }


# --------------------------------------------------------------------------
# Map: line geometries colored by exposure + a hazard selector
# --------------------------------------------------------------------------
_BIN_EDGES = [0.0, 0.25, 0.5, 0.75, 1.0001]
_BIN_LABELS = ["0–25%", "25–50%", "50–75%", "75–100%"]


def _view_metric_by_asset(
    impact: pd.DataFrame | None,
    metric: str,
    hazard: str | None = None,
) -> pd.Series:
    """Per-asset mean of ``metric`` (optionally within one hazard).

    Mean (typical exposure intensity) differentiates assets spatially better
    than peak, which saturates once any storm hits.
    """
    if impact is None or impact.empty or metric not in impact.columns:
        return pd.Series(dtype=float)
    df = impact if hazard is None else impact[impact.get("hazard") == hazard]
    return df.groupby("asset_id")[metric].mean()


def _line_geometries(registry: pd.DataFrame) -> dict[str, tuple[list, list]]:
    """Map each line asset_id to (lat, lon) vertex lists (None-separated)."""
    if "geometry_type" not in registry:
        return {}
    out: dict[str, tuple[list, list]] = {}
    for _, row in registry[registry["geometry_type"] == "line"].iterrows():
        try:
            geom = _wkt.loads(row["geometry_wkt"])
        except Exception:
            continue
        lat: list = []
        lon: list = []
        parts = geom.geoms if geom.geom_type.startswith("Multi") else [geom]
        for part in parts:
            if part.geom_type != "LineString":
                continue
            xs, ys = part.xy
            lon += list(xs) + [None]
            lat += list(ys) + [None]
        if lat:
            out[row["asset_id"]] = (lat, lon)
    return out


def infrastructure_map(
    registry: pd.DataFrame,
    impact: pd.DataFrame | None = None,
    *,
    metric: str = "outage_probability",
    title: str | None = None,
    height: int = 660,
    map_style: str = _MAP_STYLE,
    hazard_selector: bool = True,
    highlight_ids: set[str] | None = None,
) -> go.Figure:
    """Map transmission lines colored by exposure + capacity-sized generation.

    Lines are drawn from ``geometry_wkt`` and binned by their peak ``metric``
    (4 exposure bands). Generation markers are sized by ``capacity_mw`` and
    colored by the same metric. When ``impact`` spans multiple hazards and
    ``hazard_selector`` is set, a dropdown switches the coloring per hazard.
    """
    from plotly.colors import sample_colorscale

    fig = go.Figure()
    line_geoms = _line_geometries(registry)
    pts = registry[registry.get("geometry_type") != "line"] if "geometry_type" in registry else registry
    bin_colors = sample_colorscale(_RISK_SCALE, [0.15, 0.4, 0.65, 0.9])

    # Views: "All hazards (peak)" + one per hazard (when multiple present).
    hazards: list[str] = []
    if impact is not None and not impact.empty and "hazard" in impact:
        hazards = sorted(impact["hazard"].dropna().unique().tolist())
    views: list[tuple[str, str | None]] = [("All hazards", None)]
    if hazard_selector and len(hazards) > 1:
        views += [(h, h) for h in hazards]

    # Marker sizes (capacity) are view-invariant — compute once.
    if "capacity_mw" in pts:
        cap = pd.to_numeric(pts["capacity_mw"], errors="coerce")
    else:
        cap = pd.Series([float("nan")] * len(pts), index=pts.index)
    cap_default = float(cap.median()) if cap.notna().any() else 30.0
    sizes = cap.fillna(cap_default).astype(float)
    s_lo, s_hi = float(sizes.min()) if len(sizes) else 0.0, float(sizes.max()) if len(sizes) else 1.0
    px_size = (8.0 + 22.0 * ((sizes - s_lo) / ((s_hi - s_lo) or 1.0))).astype(float)

    view_trace_idx: list[list[int]] = []
    for vi, (_, hz) in enumerate(views):
        idx: list[int] = []
        peak = _view_metric_by_asset(impact, metric, hz)

        # Line bins
        line_vals = {a: float(peak.get(a, 0.0)) for a in line_geoms}
        for b in range(4):
            lo, hi = _BIN_EDGES[b], _BIN_EDGES[b + 1]
            lat: list = []
            lon: list = []
            for a, (la, lo_) in line_geoms.items():
                if lo <= line_vals[a] < hi:
                    lat += la
                    lon += lo_
            fig.add_trace(
                go.Scattermap(
                    lat=lat,
                    lon=lon,
                    mode="lines",
                    line=dict(width=2.0, color=bin_colors[b]),
                    name=_BIN_LABELS[b],
                    legendgroup="lines",
                    showlegend=(vi == 0),
                    visible=(vi == 0),
                    hoverinfo="skip",
                )
            )
            idx.append(len(fig.data) - 1)

        # Generation markers
        if not pts.empty:
            color = pd.to_numeric(pts["asset_id"].map(peak), errors="coerce").fillna(0.0)
            fig.add_trace(
                go.Scattermap(
                    lat=pts["centroid_lat"],
                    lon=pts["centroid_lon"],
                    mode="markers",
                    marker=dict(
                        size=px_size,
                        color=color,
                        colorscale=_RISK_SCALE,
                        cmin=0,
                        cmax=1,
                        showscale=True,
                        colorbar=dict(title="mean<br>" + metric.split("_")[0], x=1.0),
                        opacity=0.9,
                    ),
                    text=pts["asset_id"],
                    name="Generation",
                    legendgroup="gen",
                    showlegend=(vi == 0),
                    visible=(vi == 0),
                    hovertemplate="%{text}<br>mean=%{marker.color:.2f}<extra></extra>",
                )
            )
            idx.append(len(fig.data) - 1)
        view_trace_idx.append(idx)

    center = _default_center(registry)
    layout = dict(
        map=dict(style=map_style, center=center, zoom=8),
        title=title or "Energy infrastructure — exposure",
        margin=dict(l=0, r=0, t=70, b=0),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=0.99, x=0.0, title="line exposure"),
        template=_TEMPLATE,
    )

    if len(views) > 1:
        n = len(fig.data)
        buttons = []
        for vi, (label, _) in enumerate(views):
            vis = [False] * n
            for t in view_trace_idx[vi]:
                vis[t] = True
            buttons.append(
                dict(
                    label=label,
                    method="update",
                    args=[{"visible": vis}, {"title": f"{title or 'Energy infrastructure'} — {label}"}],
                )
            )
        layout["updatemenus"] = [
            dict(
                buttons=buttons,
                direction="down",
                showactive=True,
                x=0.0,
                xanchor="left",
                y=1.0,
                yanchor="top",
                pad=dict(l=4, t=4),
                bgcolor="#ffffff",
            )
        ]

    fig.update_layout(**layout)

    # Search highlight: a bright halo on matched assets, drawn last (on top) so
    # it survives the hazard-selector toggles, and recenter/zoom onto them.
    if highlight_ids and "asset_id" in registry:
        hl = registry[registry["asset_id"].isin(highlight_ids)]
        have_xy = {"centroid_lat", "centroid_lon"} <= set(hl.columns)
        if not hl.empty and have_xy:
            fig.add_trace(
                go.Scattermap(
                    lat=hl["centroid_lat"],
                    lon=hl["centroid_lon"],
                    mode="markers",
                    marker=dict(size=26, color="#00b3ff", opacity=0.55),
                    name="🔍 search match",
                    text=hl["asset_id"],
                    showlegend=True,
                    hovertemplate="match: %{text}<extra></extra>",
                )
            )
            fig.update_layout(
                map_center={"lat": float(hl["centroid_lat"].mean()), "lon": float(hl["centroid_lon"].mean())},
                map_zoom=9 if len(hl) > 1 else 11,
            )
    return fig


# Backward-compatible alias (points-only map).
def asset_impact_map(
    registry: pd.DataFrame,
    impact: pd.DataFrame | None = None,
    *,
    metric: str = "outage_probability",
    title: str | None = None,
    height: int = 600,
    map_style: str = _MAP_STYLE,
) -> go.Figure:
    """Backward-compatible map (now backed by :func:`infrastructure_map`)."""
    return infrastructure_map(
        registry,
        impact,
        metric=metric,
        title=title,
        height=height,
        map_style=map_style,
    )


# --------------------------------------------------------------------------
# Breakdowns
# --------------------------------------------------------------------------
def dollar_risk_ranking(
    exposure: pd.DataFrame,
    *,
    top_n: int = 20,
    title: str | None = None,
    height: int = 500,
) -> go.Figure:
    """Horizontal bar of the top assets by total dollar-risk."""
    risk = _total_risk_by_asset(exposure)
    if risk.empty:
        return go.Figure(layout={"title": title or "Economic exposure (no data)"})
    ranked = risk.sort_values(ascending=False).head(top_n).reset_index().sort_values("dollar_risk")
    fig = px.bar(
        ranked,
        x="dollar_risk",
        y="asset_id",
        orientation="h",
        labels={"dollar_risk": "Total $ at risk", "asset_id": "Asset"},
        height=height,
        template=_TEMPLATE,
        color="dollar_risk",
        color_continuous_scale=_RISK_SCALE,
    )
    fig.update_layout(
        title=title or f"Top {min(top_n, len(ranked))} assets by economic exposure",
        margin=dict(l=0, r=0, t=50, b=0),
        coloraxis_showscale=False,
    )
    return fig


def risk_by_type(
    exposure: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    title: str | None = None,
    height: int = 360,
) -> go.Figure:
    """Bar of total dollar-risk grouped by asset type/subtype."""
    if exposure.empty:
        return go.Figure(layout={"title": title or "Exposure by type (no data)"})
    cols = [c for c in ("asset_type", "asset_subtype") if c in registry]
    merged = exposure.merge(
        registry[["asset_id", *cols]].drop_duplicates("asset_id"),
        on="asset_id",
        how="left",
    )
    key = "asset_subtype" if "asset_subtype" in merged else "asset_type"
    agg = merged.groupby(key, dropna=False)["dollar_risk"].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(
        agg,
        x=key,
        y="dollar_risk",
        template=_TEMPLATE,
        height=height,
        labels={"dollar_risk": "$ at risk", key: "Asset class"},
        color="dollar_risk",
        color_continuous_scale=_RISK_SCALE,
    )
    fig.update_layout(
        title=title or "Exposure by asset class", margin=dict(l=0, r=0, t=50, b=0), coloraxis_showscale=False
    )
    return fig


def risk_by_hazard(
    exposure: pd.DataFrame,
    *,
    title: str | None = None,
    height: int = 360,
) -> go.Figure:
    """Bar of total dollar-risk grouped by hazard."""
    if exposure.empty or "hazard" not in exposure:
        return go.Figure(layout={"title": title or "Exposure by hazard (no data)"})
    agg = exposure.groupby("hazard")["dollar_risk"].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(
        agg,
        x="hazard",
        y="dollar_risk",
        template=_TEMPLATE,
        height=height,
        labels={"dollar_risk": "$ at risk", "hazard": "Hazard"},
        color="hazard",
    )
    fig.update_layout(title=title or "Exposure by hazard", margin=dict(l=0, r=0, t=50, b=0), showlegend=False)
    return fig


def top_assets_table(
    exposure: pd.DataFrame,
    registry: pd.DataFrame,
    impact: pd.DataFrame | None = None,
    *,
    top_n: int = 12,
    title: str | None = None,
) -> go.Figure:
    """Table of the highest-exposure assets with key attributes."""
    risk = _total_risk_by_asset(exposure)
    if risk.empty:
        return go.Figure(layout={"title": title or "Top assets (no data)"})
    top = risk.sort_values(ascending=False).head(top_n).rename("dollar_risk").reset_index()
    attrs = [c for c in ("asset_type", "asset_subtype", "voltage_kv", "capacity_mw") if c in registry]
    top = top.merge(registry[["asset_id", *attrs]].drop_duplicates("asset_id"), on="asset_id", how="left")
    outage = _mean_metric_by_asset(impact, "outage_probability")
    top["mean_outage"] = top["asset_id"].map(outage).round(2)
    top["dollar_risk"] = top["dollar_risk"].map(lambda v: f"${v:,.0f}")

    headers = ["Asset", "Type", "Subtype", "kV", "MW", "Outage", "$ at risk"]
    cols = [
        "asset_id",
        "asset_type",
        "asset_subtype",
        "voltage_kv",
        "capacity_mw",
        "mean_outage",
        "dollar_risk",
    ]
    cells = [top[c] if c in top else [""] * len(top) for c in cols]
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(values=headers, fill_color="#2b3a55", font=dict(color="white"), align="left"),
                cells=dict(values=cells, align="left", fill_color=[["#f6f8fb", "#ffffff"] * len(top)]),
            )
        ]
    )
    fig.update_layout(
        title=title or f"Top {min(top_n, len(top))} assets by exposure",
        margin=dict(l=0, r=0, t=50, b=0),
        height=60 + 28 * len(top),
    )
    return fig


def consequence_time_series(
    consequence: pd.DataFrame,
    *,
    metric: str = "load_not_served_mw",
    title: str | None = None,
    height: int = 380,
) -> go.Figure:
    """Line chart of a network-consequence metric over time, per hazard."""
    if consequence.empty or metric not in consequence.columns:
        return go.Figure(layout={"title": title or f"{metric} (no data)"})
    color = "hazard" if "hazard" in consequence.columns else None
    fig = px.line(
        consequence.sort_values("date"),
        x="date",
        y=metric,
        color=color,
        markers=True,
        height=height,
        template=_TEMPLATE,
    )
    fig.update_layout(title=title or metric.replace("_", " ").title(), margin=dict(l=0, r=0, t=50, b=0))
    return fig


# --------------------------------------------------------------------------
# Full report
# --------------------------------------------------------------------------
_CSS = """
<style>
  body { font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
         margin: 0; background: #eef1f5; color: #1c2530; }
  .hdr { background: #1c2530; color: #fff; padding: 18px 28px; }
  .hdr h1 { margin: 0 0 4px 0; font-size: 22px; }
  .hdr .sub { color: #9fb0c4; font-size: 13px; }
  .kpis { display: flex; flex-wrap: wrap; gap: 14px; padding: 18px 28px; }
  .kpi { background: #fff; border-radius: 10px; padding: 14px 18px; min-width: 150px;
         box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .kpi .v { font-size: 24px; font-weight: 700; }
  .kpi .l { font-size: 12px; color: #61728a; margin-top: 2px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; padding: 0 28px 28px; }
  .card { background: #fff; border-radius: 10px; padding: 8px;
          box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .full { grid-column: 1 / -1; }
</style>
"""


def _kpi_html(kpis: dict[str, str]) -> str:
    tiles = "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{k}</div></div>' for k, v in kpis.items()
    )
    return f'<div class="kpis">{tiles}</div>'


def ep_curve_chart(
    ep_curve: pd.DataFrame,
    *,
    title: str | None = None,
    height: int = 380,
) -> go.Figure:
    """Exceedance-probability curve: portfolio loss vs return period (log-x)."""
    if ep_curve is None or ep_curve.empty or "return_period" not in ep_curve:
        return go.Figure(layout={"title": title or "EP curve (no data)"})
    df = ep_curve.dropna(subset=["return_period"]).sort_values("return_period")
    df = df[df["return_period"] >= 1.0]
    fig = px.line(
        df,
        x="return_period",
        y="loss_usd",
        log_x=True,
        markers=False,
        labels={"return_period": "Return period (years)", "loss_usd": "Loss ($)"},
        template=_TEMPLATE,
        height=height,
    )
    fig.update_traces(line_color="#c0392b")
    fig.update_layout(title=title or "Exceedance-probability (loss) curve", margin=dict(l=0, r=0, t=50, b=0))
    return fig


def risk_metrics_table(
    metrics_summary: pd.DataFrame | None,
    capital_summary: pd.DataFrame | None = None,
    *,
    title: str | None = None,
) -> go.Figure:
    """Table of headline actuarial metrics (AAL, PML, VaR/TVaR, capital)."""
    parts = []
    for df, val_col in ((metrics_summary, "value_usd"), (capital_summary, "value_usd")):
        if df is not None and not df.empty and val_col in df:
            parts.append(df[["metric", val_col]].rename(columns={val_col: "value_usd"}))
    if not parts:
        return go.Figure(layout={"title": title or "Risk metrics (no data)"})
    tbl = pd.concat(parts, ignore_index=True).drop_duplicates("metric")
    values = [tbl["metric"], [f"${v:,.0f}" for v in tbl["value_usd"]]]
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=["Metric", "Value"], fill_color="#2b3a55", font=dict(color="white"), align="left"
                ),
                cells=dict(values=values, align="left", fill_color=[["#f6f8fb", "#ffffff"] * len(tbl)]),
            )
        ]
    )
    fig.update_layout(
        title=title or "Actuarial risk metrics", margin=dict(l=0, r=0, t=50, b=0), height=60 + 26 * len(tbl)
    )
    return fig


def _card(fig: go.Figure, *, first: bool, full: bool = False) -> str:
    cls = "card full" if full else "card"
    inner = figure_to_html(fig, include_plotlyjs=("cdn" if first else False), full_html=False)
    return f'<div class="{cls}">{inner}</div>'


def exposure_report_html(
    registry: pd.DataFrame,
    impact: pd.DataFrame,
    *,
    exposure: pd.DataFrame | None = None,
    consequence: pd.DataFrame | None = None,
    consequence_metric: str = "load_not_served_mw",
    ep_curve: pd.DataFrame | None = None,
    metrics_summary: pd.DataFrame | None = None,
    capital_summary: pd.DataFrame | None = None,
    title: str = "Energy-asset exposure report",
    subtitle: str | None = None,
) -> str:
    """Compose a KPI header + all panels into one styled, self-contained HTML page."""
    kpis = compute_kpis(registry, impact, exposure, consequence)
    n_hazards = impact["hazard"].nunique() if "hazard" in impact else 1
    sub = subtitle or (
        f"{len(registry):,} assets &middot; {n_hazards} hazard(s) &middot; "
        "asset registry → fragility → simulation → market"
    )

    cards: list[str] = []
    cards.append(_card(infrastructure_map(registry, impact), first=True, full=True))
    if exposure is not None and not exposure.empty:
        cards.append(_card(risk_by_type(exposure, registry), first=False))
        if "hazard" in exposure and exposure["hazard"].nunique() > 1:
            cards.append(_card(risk_by_hazard(exposure), first=False))
        else:
            cards.append(_card(dollar_risk_ranking(exposure, top_n=12), first=False))
        cards.append(_card(top_assets_table(exposure, registry, impact), first=False, full=True))
    if consequence is not None and not consequence.empty:
        cards.append(
            _card(
                consequence_time_series(consequence, metric=consequence_metric),
                first=False,
                full=True,
            )
        )
    # actuarial panels
    if ep_curve is not None and not ep_curve.empty:
        cards.append(_card(ep_curve_chart(ep_curve), first=False))
    if (metrics_summary is not None and not metrics_summary.empty) or (
        capital_summary is not None and not capital_summary.empty
    ):
        cards.append(_card(risk_metrics_table(metrics_summary, capital_summary), first=False))

    body = (
        f'<div class="hdr"><h1>{title}</h1><div class="sub">{sub}</div></div>'
        + _kpi_html(kpis)
        + f'<div class="grid">{"".join(cards)}</div>'
    )
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title>{_CSS}</head><body>{body}</body></html>"
    )
