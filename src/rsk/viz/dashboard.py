"""Interactive exposure dashboard (Dash app, optional ``dashboard`` extra).

A running web app over the L4 parquet outputs (``asset_registry`` + per-hazard
``impact`` / ``market`` / ``consequence``). It adds true interactivity on top of
the self-contained HTML report: filter by hazard / asset type / date window /
map metric, and click a map asset to drill into its detail.

The data + figure logic is factored into pure functions (:func:`load_l4_outputs`,
:func:`filter_frames`, :func:`render_panels`) that are unit-testable without a
running server; :func:`build_app` and :func:`serve` wire them into Dash. The
``dash`` import is guarded so the base platform installs without it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from rsk.viz import exposure as _ex

logger = logging.getLogger(__name__)

try:  # optional dependency
    import dash
    from dash import Input, Output, dcc, html

    _HAS_DASH = True
except ImportError:  # pragma: no cover - exercised only without the extra
    dash = None
    _HAS_DASH = False


def dashboard_available() -> bool:
    """True if the ``dashboard`` extra (dash) is importable."""
    return _HAS_DASH


# --------------------------------------------------------------------------
# Data layer (pure)
# --------------------------------------------------------------------------
def _concat_parquets(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.parquet")) if folder.exists() else []
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_l4_outputs(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load the L4 frames written by ``state_runner`` for one state.

    Expects ``<data_dir>/assets/asset_registry.parquet`` plus per-hazard parquet
    under ``impact/``, ``market/`` and ``consequence/``.
    """
    d = Path(data_dir)
    reg_path = d / "assets" / "asset_registry.parquet"
    registry = pd.read_parquet(reg_path) if reg_path.exists() else pd.DataFrame()
    return {
        "registry": registry,
        "impact": _concat_parquets(d / "impact"),
        "market": _concat_parquets(d / "market"),
        "consequence": _concat_parquets(d / "consequence"),
    }


def available_filters(frames: dict[str, pd.DataFrame]) -> dict:
    """Derive the filter option sets from the loaded frames."""
    impact = frames.get("impact", pd.DataFrame())
    registry = frames.get("registry", pd.DataFrame())
    hazards = sorted(impact["hazard"].dropna().unique().tolist()) if "hazard" in impact else []
    types = sorted(registry["asset_type"].dropna().unique().tolist()) if "asset_type" in registry else []
    dates = sorted(impact["date"].astype(str).unique().tolist()) if "date" in impact else []
    return {"hazards": hazards, "asset_types": types, "dates": dates}


def filter_frames(
    frames: dict[str, pd.DataFrame],
    *,
    hazards: list[str] | None = None,
    asset_types: list[str] | None = None,
    date_range: tuple[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Return frames filtered by hazard / asset type / date window."""
    registry = frames.get("registry", pd.DataFrame()).copy()
    if asset_types and "asset_type" in registry:
        registry = registry[registry["asset_type"].isin(asset_types)]
    keep_ids = set(registry["asset_id"]) if "asset_id" in registry else None

    out = {"registry": registry}
    for key in ("impact", "market", "consequence"):
        df = frames.get(key, pd.DataFrame()).copy()
        if df.empty:
            out[key] = df
            continue
        if hazards and "hazard" in df:
            df = df[df["hazard"].isin(hazards)]
        if date_range and "date" in df:
            lo, hi = date_range
            ds = df["date"].astype(str)
            df = df[(ds >= lo) & (ds <= hi)]
        # consequence is network-level (no asset_id) — don't id-filter it.
        if keep_ids is not None and "asset_id" in df:
            df = df[df["asset_id"].isin(keep_ids)]
        out[key] = df
    return out


def render_panels(
    frames: dict[str, pd.DataFrame],
    *,
    hazards: list[str] | None = None,
    asset_types: list[str] | None = None,
    date_range: tuple[str, str] | None = None,
    metric: str = "outage_probability",
    consequence_metric: str = "load_not_served_mw",
    highlight_ids: set[str] | None = None,
) -> dict:
    """Build every dashboard figure + KPI dict for the current filter state.

    Pure: takes loaded frames, returns plotly figures + a KPI dict. The Dash
    callback simply forwards its control values here. ``highlight_ids`` draws a
    search-match halo on the map and recenters onto it.
    """
    f = filter_frames(frames, hazards=hazards, asset_types=asset_types, date_range=date_range)
    reg, imp, mkt, cons = f["registry"], f["impact"], f["market"], f["consequence"]

    kpis = _ex.compute_kpis(reg, imp, mkt, cons)
    multi_hazard = "hazard" in mkt and mkt["hazard"].nunique() > 1
    return {
        "kpis": kpis,
        "map": _ex.infrastructure_map(reg, imp, metric=metric, highlight_ids=highlight_ids),
        "breakdown": _ex.risk_by_hazard(mkt) if multi_hazard else _ex.dollar_risk_ranking(mkt, top_n=12),
        "by_type": _ex.risk_by_type(mkt, reg),
        "table": _ex.top_assets_table(mkt, reg, imp),
        "consequence": _ex.consequence_time_series(cons, metric=consequence_metric),
    }


def asset_detail(frames: dict[str, pd.DataFrame], asset_id: str) -> list:
    """Return Dash children describing one asset (for the click drill-down)."""
    reg = frames.get("registry", pd.DataFrame())
    row = reg[reg["asset_id"] == asset_id]
    if row.empty:
        return [html.Em("Asset not found.")]
    r = row.iloc[0]
    mkt = frames.get("market", pd.DataFrame())
    risk = float(mkt[mkt["asset_id"] == asset_id]["dollar_risk"].sum()) if "asset_id" in mkt else 0.0
    fields = [
        ("Asset", asset_id),
        ("Type", r.get("asset_type")),
        ("Subtype", r.get("asset_subtype")),
        ("Operator", r.get("operator")),
        ("Voltage (kV)", r.get("voltage_kv")),
        ("Capacity (MW)", r.get("capacity_mw")),
        ("Total $ at risk", f"${risk:,.0f}"),
    ]
    return [html.H4(asset_id)] + [html.Div([html.B(f"{k}: "), str(v)]) for k, v in fields if v is not None]


_SEARCH_COLS = [
    "asset_id",
    "asset_type",
    "asset_subtype",
    "voltage_kv",
    "capacity_mw",
    "operator",
    "dollar_risk",
]


def search_assets(
    frames: dict[str, pd.DataFrame],
    query: str | None,
    *,
    limit: int = 15,
) -> pd.DataFrame:
    """Case-insensitive substring search over asset id / operator / type / fuel.

    Returns the matching assets (ranked by total dollar-risk, capped at
    ``limit``) with their key attributes. An empty/blank query returns no rows.
    """
    reg = frames.get("registry", pd.DataFrame())
    if reg.empty or not query or not str(query).strip():
        return pd.DataFrame(columns=[c for c in _SEARCH_COLS if c in reg] or _SEARCH_COLS)
    q = str(query).strip().lower()
    fields = [c for c in ("asset_id", "operator", "asset_subtype", "asset_type", "fuel_type") if c in reg]
    mask = pd.Series(False, index=reg.index)
    for c in fields:
        mask = mask | reg[c].astype(str).str.lower().str.contains(q, na=False, regex=False)
    matches = reg[mask].copy()

    mkt = frames.get("market", pd.DataFrame())
    if "asset_id" in mkt and not mkt.empty:
        risk = mkt.groupby("asset_id")["dollar_risk"].sum()
        matches["dollar_risk"] = matches["asset_id"].map(risk).fillna(0.0)
    else:
        matches["dollar_risk"] = 0.0
    matches = matches.sort_values("dollar_risk", ascending=False).head(limit)
    keep = [c for c in _SEARCH_COLS if c in matches]
    return matches[keep].reset_index(drop=True)


# --------------------------------------------------------------------------
# Dash app
# --------------------------------------------------------------------------
def _require_dash() -> None:
    if not _HAS_DASH:
        raise ImportError(
            "The interactive dashboard requires the 'dashboard' extra. "
            "Install with: pip install 'hazard-platform[dashboard]'"
        )


def build_app(
    data_dir: str | Path | None = None,
    frames: dict[str, pd.DataFrame] | None = None,
    *,
    title: str = "hzrd — energy-asset exposure",
):
    """Construct the Dash app over loaded L4 frames (data_dir or frames)."""
    _require_dash()
    if frames is None:
        if data_dir is None:
            raise ValueError("provide data_dir or frames")
        frames = load_l4_outputs(data_dir)
    opts = available_filters(frames)
    dates = opts["dates"]

    app = dash.Dash(__name__, title=title)
    controls = html.Div(
        className="controls",
        children=[
            html.Div(
                [
                    html.Label("Hazards"),
                    dcc.Dropdown(
                        id="f-hazard",
                        multi=True,
                        options=[{"label": h, "value": h} for h in opts["hazards"]],
                        value=opts["hazards"],
                    ),
                ]
            ),
            html.Div(
                [
                    html.Label("Asset types"),
                    dcc.Dropdown(
                        id="f-type",
                        multi=True,
                        options=[{"label": t, "value": t} for t in opts["asset_types"]],
                        value=opts["asset_types"],
                    ),
                ]
            ),
            html.Div(
                [
                    html.Label("Map metric"),
                    dcc.Dropdown(
                        id="f-metric",
                        clearable=False,
                        options=[
                            {"label": m, "value": m}
                            for m in ("outage_probability", "derate_fraction", "flow_reduction")
                        ],
                        value="outage_probability",
                    ),
                ]
            ),
            html.Div(
                [
                    html.Label("Date window"),
                    dcc.RangeSlider(
                        id="f-date",
                        min=0,
                        max=max(len(dates) - 1, 0),
                        step=1,
                        value=[0, max(len(dates) - 1, 0)],
                        marks={i: dates[i][5:] for i in range(0, len(dates), max(len(dates) // 6, 1))}
                        if dates
                        else {},
                    ),
                ],
                style={"flex": "2 1 320px"},
            ),
            html.Div(
                [
                    html.Label("Search assets"),
                    dcc.Input(
                        id="f-search",
                        type="text",
                        debounce=True,
                        placeholder="id / operator / fuel…",
                        style={"width": "100%"},
                    ),
                ]
            ),
        ],
    )

    app.layout = html.Div(
        [
            html.Div(className="hdr", children=[html.H1(title)]),
            html.Div(id="kpis", className="kpis"),
            controls,
            html.Div(
                className="grid",
                children=[
                    html.Div(dcc.Graph(id="g-map"), className="card full"),
                    html.Div(dcc.Graph(id="g-breakdown"), className="card"),
                    html.Div(dcc.Graph(id="g-type"), className="card"),
                    html.Div(dcc.Graph(id="g-table"), className="card full"),
                    html.Div(dcc.Graph(id="g-cons"), className="card full"),
                    html.Div(id="search-results", className="card"),
                    html.Div(id="asset-detail", className="card"),
                ],
            ),
            dcc.Store(id="store-meta"),
        ]
    )
    app.index_string = _index_html(title)

    @app.callback(
        Output("kpis", "children"),
        Output("g-map", "figure"),
        Output("g-breakdown", "figure"),
        Output("g-type", "figure"),
        Output("g-table", "figure"),
        Output("g-cons", "figure"),
        Input("f-hazard", "value"),
        Input("f-type", "value"),
        Input("f-metric", "value"),
        Input("f-date", "value"),
        Input("f-search", "value"),
    )
    def _update(hazards, types, metric, date_idx, search_q):
        dr = None
        if dates and date_idx:
            lo = dates[max(0, min(date_idx[0], len(dates) - 1))]
            hi = dates[max(0, min(date_idx[1], len(dates) - 1))]
            dr = (lo, hi)
        highlight = (
            set(search_assets(frames, search_q)["asset_id"]) if search_q and str(search_q).strip() else None
        )
        p = render_panels(
            frames,
            hazards=hazards,
            asset_types=types,
            date_range=dr,
            metric=metric or "outage_probability",
            highlight_ids=highlight,
        )
        kpi_cards = [
            html.Div(className="kpi", children=[html.Div(v, className="v"), html.Div(k, className="l")])
            for k, v in p["kpis"].items()
        ]
        return (kpi_cards, p["map"], p["breakdown"], p["by_type"], p["table"], p["consequence"])

    @app.callback(
        Output("asset-detail", "children"),
        Input("g-map", "clickData"),
    )
    def _detail(click):
        if not click or not click.get("points"):
            return [html.Em("Click a generation marker to see asset detail.")]
        aid = click["points"][0].get("text")
        return asset_detail(frames, aid) if aid else [html.Em("No asset id.")]

    @app.callback(
        Output("search-results", "children"),
        Input("f-search", "value"),
    )
    def _search(query):
        if not query or not str(query).strip():
            return [html.Em("Search assets by id, operator, or fuel.")]
        matches = search_assets(frames, query)
        if matches.empty:
            return [html.Em(f"No assets match “{query}”.")]
        return search_results_children(matches, query)

    return app


def search_results_children(matches: pd.DataFrame, query: str) -> list:
    """Render search-match rows as a compact HTML table (Dash children)."""
    headers = [c for c in _SEARCH_COLS if c in matches]
    label = {
        "asset_id": "Asset",
        "asset_type": "Type",
        "asset_subtype": "Subtype",
        "voltage_kv": "kV",
        "capacity_mw": "MW",
        "operator": "Operator",
        "dollar_risk": "$ at risk",
    }

    def fmt(col, val):
        if pd.isna(val):
            return ""
        return f"${val:,.0f}" if col == "dollar_risk" else str(val)

    head = html.Tr([html.Th(label.get(c, c)) for c in headers])
    rows = [html.Tr([html.Td(fmt(c, r[c])) for c in headers]) for _, r in matches.iterrows()]
    return [
        html.Div(
            f"{len(matches)} match(es) for “{query}”",
            style={"fontSize": "12px", "color": "#61728a", "marginBottom": "6px"},
        ),
        html.Table(
            [html.Thead(head), html.Tbody(rows)],
            style={"width": "100%", "fontSize": "13px", "borderCollapse": "collapse"},
        ),
    ]


def _index_html(title: str) -> str:
    return (
        "<!DOCTYPE html><html><head>{%metas%}<title>" + title + "</title>{%favicon%}"
        "{%css%}<style>"
        "body{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:0;"
        "background:#eef1f5;color:#1c2530}.hdr{background:#1c2530;color:#fff;padding:14px 24px}"
        ".hdr h1{margin:0;font-size:20px}.controls{display:flex;flex-wrap:wrap;gap:14px;"
        "padding:14px 24px;align-items:flex-end}.controls>div{flex:1 1 200px}"
        ".kpis{display:flex;flex-wrap:wrap;gap:12px;padding:14px 24px}.kpi{background:#fff;"
        "border-radius:10px;padding:12px 16px;min-width:130px;"
        "box-shadow:0 1px 3px rgba(0,0,0,.08)}"
        ".kpi .v{font-size:22px;font-weight:700}.kpi .l{font-size:12px;color:#61728a}"
        ".grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:0 24px 24px}"
        ".card{background:#fff;border-radius:10px;padding:8px;"
        "box-shadow:0 1px 3px rgba(0,0,0,.08)}"
        ".full{grid-column:1/-1}</style></head><body>{%app_entry%}<footer>{%config%}"
        "{%scripts%}{%renderer%}</footer></body></html>"
    )


def serve(data_dir: str | Path, *, host: str = "127.0.0.1", port: int = 8050, debug: bool = False) -> None:
    """Build and run the dashboard server over ``data_dir``."""
    _require_dash()
    app = build_app(data_dir)
    logger.info("dashboard serving %s at http://%s:%d", data_dir, host, port)
    app.run(host=host, port=port, debug=debug)
