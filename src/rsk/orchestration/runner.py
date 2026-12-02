"""rsk state runner.

Drives the `hzrd` hazard platform to produce gold hazard tables, then runs the
rsk risk-decoration chain over them: asset registry + grid snapping → hazard
inheritance → fragility impact → network consequence → market exposure →
exposure dashboard. Everything downstream of the gold hazard tables lives here.

`rsk` depends on `hzrd` (unidirectional): it imports `hazard_platform` for the
hazard producer (`run_one_state`), the hazard→column map (`HAZARD_PIPELINES`),
state bounding boxes, and the source cache. All risk logic is rsk's own.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path

import pandas as pd

from hazard_platform.orchestration.state_bbox import (
    StateBBox,
    bbox_for_state,
    recommend_h3_resolution,
)
from hazard_platform.orchestration.state_runner import (
    HAZARD_PIPELINES,
    run_one_state,
)
from hazard_platform.sources.cache import SourceCache, default_cache_dir

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Risk-decoration steps (ported from hzrd state_runner's L4 hooks)
# ---------------------------------------------------------------------------
def _build_asset_registry(
    state: StateBBox,
    h3_resolution: int,
    cache: SourceCache,
    out_dir: Path,
    *,
    download: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build + persist the asset registry/crosswalk for a state once.

    Returns ``(asset_registry, asset_h3_xref)``. ``download`` lets readers fetch
    missing open data (GPPD, HIFLD lines) into the cache; tests turn it off.
    """
    from rsk.assets.config import AssetRegistryConfig
    from rsk.assets.pipeline import AssetRegistryPipeline

    config = AssetRegistryConfig(
        h3_resolution=h3_resolution,
        download_sources=download,
    )
    tables = AssetRegistryPipeline(config=config).run(bbox=state, cache=cache)
    registry, xref = tables["asset_registry"], tables["asset_h3_xref"]

    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    registry.to_parquet(assets_dir / "asset_registry.parquet", index=False)
    xref.to_parquet(assets_dir / "asset_h3_xref.parquet", index=False)
    logger.info("assets: %d registered, %d asset/cell pairs", len(registry), len(xref))
    return registry, xref


def _decorate_with_assets(
    golds: dict[str, pd.DataFrame],
    xref: pd.DataFrame,
    out_dir: Path,
) -> None:
    """For every gold hazard, write the coverage-weighted asset-hazard table."""
    from rsk.assets.registry import inherit_hazard

    if xref.empty:
        logger.warning("assets: empty registry; skipping asset-hazard join")
        return
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    col_map = dict(HAZARD_PIPELINES)
    for hazard, gold in golds.items():
        hazard_col = col_map.get(hazard)
        if hazard_col is None or hazard_col not in gold.columns:
            continue
        asset_hazard = inherit_hazard(gold, xref, hazard_col=hazard_col)
        path = assets_dir / f"{hazard}.parquet"
        asset_hazard.to_parquet(path, index=False)
        logger.info("assets: wrote %s (%d asset-days)", path, len(asset_hazard))


def _decorate_with_impact(
    golds: dict[str, pd.DataFrame],
    registry: pd.DataFrame,
    xref: pd.DataFrame,
    out_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Run fragility per hazard, writing ``<out>/impact/<hazard>.parquet``.

    Returns the per-hazard impact frames so downstream sim/market reuse them.
    """
    from rsk.assets.registry import inherit_hazard
    from rsk.fragility.pipeline import FragilityPipeline

    impacts: dict[str, pd.DataFrame] = {}
    if xref.empty:
        logger.warning("impact: empty registry; skipping fragility")
        return impacts
    impact_dir = out_dir / "impact"
    impact_dir.mkdir(parents=True, exist_ok=True)
    fragility = FragilityPipeline()
    col_map = dict(HAZARD_PIPELINES)
    for hazard, gold in golds.items():
        hazard_col = col_map.get(hazard)
        if hazard_col is None or hazard_col not in gold.columns:
            continue
        asset_hazard = inherit_hazard(
            gold,
            xref,
            hazard_col=hazard_col,
            out_col="asset_hazard_index",
        )
        impact = fragility.run(asset_hazard, registry, hazard=hazard)
        path = impact_dir / f"{hazard}.parquet"
        impact.to_parquet(path, index=False)
        logger.info("impact: wrote %s (%d asset-days)", path, len(impact))
        impacts[hazard] = impact
    return impacts


def _decorate_with_consequence(
    impacts: dict[str, pd.DataFrame],
    registry: pd.DataFrame,
    out_dir: Path,
    *,
    adapter: str = "mock",
) -> None:
    """Run a sim adapter per hazard → ``<out>/consequence/<hazard>.parquet``."""
    if not impacts:
        logger.warning("consequence: no impact frames; skipping sim")
        return
    if adapter == "pandapower":
        from rsk.adapters.power.pandapower import PandapowerAdapter

        def make_adapter():
            return PandapowerAdapter()
    elif adapter == "gas":
        from rsk.adapters import GasFlowAdapter

        def make_adapter():
            return GasFlowAdapter()
    else:
        from rsk.adapters import MockSimAdapter

        def make_adapter():
            return MockSimAdapter()

    cons_dir = out_dir / "consequence"
    cons_dir.mkdir(parents=True, exist_ok=True)
    for hazard, impact in impacts.items():
        consequence = make_adapter().run(registry, impact, hazard=hazard)
        path = cons_dir / f"{hazard}.parquet"
        consequence.to_parquet(path, index=False)
        logger.info("consequence: wrote %s (%d snapshots)", path, len(consequence))


def _market_lmp_provider(iso, start, end):
    """Build a GridStatus LMP provider when an ISO is set + the extra is present."""
    if not iso:
        return None
    try:
        from rsk.market.sources.gridstatus import (
            GridStatusLMPProvider,
            gridstatus_available,
        )

        if not gridstatus_available():
            logger.warning("market: iso set but 'market' extra missing; flat default")
            return None
        return GridStatusLMPProvider(iso, start, end)
    except Exception as exc:  # pragma: no cover - network/extra guard
        logger.warning("market: LMP provider unavailable (%s); flat default", exc)
        return None


def _decorate_with_market(
    impacts: dict[str, pd.DataFrame],
    registry: pd.DataFrame,
    out_dir: Path,
    *,
    iso: str | None = None,
    start=None,
    end=None,
) -> None:
    """Value each hazard's impact at market prices → ``<out>/market/<hazard>.parquet``."""
    from rsk.market.pipeline import MarketExposurePipeline

    if not impacts:
        logger.warning("market: no impact frames; skipping exposure")
        return
    market_dir = out_dir / "market"
    market_dir.mkdir(parents=True, exist_ok=True)
    provider = _market_lmp_provider(iso, start, end)
    pipeline = MarketExposurePipeline()
    for hazard, impact in impacts.items():
        exposure = pipeline.run(impact, registry, lmp_provider=provider)
        path = market_dir / f"{hazard}.parquet"
        exposure.to_parquet(path, index=False)
        logger.info("market: wrote %s (%d asset-days)", path, len(exposure))


def _decorate_with_actuarial(
    impacts: dict[str, pd.DataFrame],
    registry: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Run the full actuarial chain over the impact/consequence/market outputs.

    loss → dependence (copula-correlated portfolio) → metrics + capital (on the
    correlated tail) → price-risk (registry) → reliability (consequence). Writes
    ``<out>/{loss,metrics,dependence,capital,price_risk,reliability}/*.parquet``.
    """
    from rsk.allocation.pipeline import AllocationPipeline
    from rsk.capital.pipeline import CapitalPipeline
    from rsk.dependence.pipeline import DependencePipeline
    from rsk.loss.config import LossConfig
    from rsk.loss.pipeline import LossPipeline
    from rsk.metrics.pipeline import MetricsPipeline
    from rsk.price_risk.pipeline import PriceRiskPipeline
    from rsk.reliability.pipeline import ReliabilityPipeline

    def _concat(folder: str):
        d = out_dir / folder
        files = sorted(d.glob("*.parquet")) if d.exists() else []
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None

    def _write(folder: str, name: str, df):
        d = out_dir / folder
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / f"{name}.parquet", index=False)

    # price risk (registry only) + reliability (consequence) run regardless of impact
    _write("price_risk", "asset_revenue_risk", PriceRiskPipeline().run(registry))
    consequence = _concat("consequence")
    if consequence is not None and not consequence.empty:
        rel = ReliabilityPipeline().run(consequence)
        _write("reliability", "daily", rel.daily)
        _write("reliability", "summary", rel.summary)

    if not impacts:
        logger.warning("actuarial: no impact frames; loss/metrics/capital skipped")
        return
    impact_all = pd.concat(impacts.values(), ignore_index=True)
    market = _concat("market")

    loss_cfg = LossConfig()
    loss = LossPipeline(loss_cfg).run(impact_all, registry, market=market)
    _write("loss", "asset_loss", loss.asset_loss)
    _write("loss", "portfolio_loss", loss.portfolio_loss)

    # dependence → correlated portfolio drives the tail metrics + capital
    dep = DependencePipeline().run(loss, registry)
    _write("dependence", "correlated_portfolio_loss", dep.correlated_portfolio_loss)
    _write("dependence", "tail_comparison", dep.tail_comparison)
    samples = dep.portfolio_samples if dep.portfolio_samples.size else loss.portfolio_samples

    metrics = MetricsPipeline().run(samples)
    _write("metrics", "ep_curve", metrics.ep_curve)
    _write("metrics", "summary", metrics.summary)

    capital = CapitalPipeline().run(samples)
    _write("capital", "summary", capital.summary)

    # allocation / rate-making on the correlated (tail-consistent) per-asset matrix
    alloc = AllocationPipeline().run(
        loss,
        registry,
        loss_config=loss_cfg,
        market=market,
        asset_samples=dep.asset_samples,
    )
    _write("allocation", "asset_rate", alloc.asset_rate)
    _write("allocation", "summary", alloc.summary)

    logger.info(
        "actuarial: AAL $%.0f, PML250 $%.0f (corr), SCR $%.0f, total premium $%.0f",
        metrics.values.get("AAL", 0.0),
        metrics.values.get("PML_250", 0.0),
        capital.values.get("solvency_capital_requirement", 0.0),
        alloc.values.get("total_technical_premium", 0.0),
    )


def _render_exposure_dashboard(out_dir: Path) -> None:
    """Render the exposure dashboard HTML from the written asset/impact parquet."""
    assets_dir = out_dir / "assets"
    registry_path = assets_dir / "asset_registry.parquet"
    impact_dir = out_dir / "impact"
    if not registry_path.exists() or not impact_dir.exists():
        return

    def _concat(folder: Path) -> pd.DataFrame:
        files = sorted(folder.glob("*.parquet")) if folder.exists() else []
        frames = [pd.read_parquet(f) for f in files]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    registry = pd.read_parquet(registry_path)
    impact = _concat(impact_dir)
    if registry.empty or impact.empty:
        logger.info("exposure dashboard: empty registry/impact; skipping")
        return

    exposure = _concat(out_dir / "market")
    consequence = _concat(out_dir / "consequence")

    def _read(p: Path) -> pd.DataFrame:
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    metrics_summary = _read(out_dir / "metrics" / "summary.parquet")
    capital_summary = _read(out_dir / "capital" / "summary.parquet")
    ep_curve = _read(out_dir / "metrics" / "ep_curve.parquet")
    try:
        from rsk.viz.exposure import exposure_report_html

        html = exposure_report_html(
            registry,
            impact,
            exposure=exposure if not exposure.empty else None,
            consequence=consequence if not consequence.empty else None,
            ep_curve=ep_curve if not ep_curve.empty else None,
            metrics_summary=metrics_summary if not metrics_summary.empty else None,
            capital_summary=capital_summary if not capital_summary.empty else None,
        )
        path = assets_dir / "exposure.html"
        path.write_text(html)
        logger.info("exposure dashboard: wrote %s", path)
    except Exception as exc:  # pragma: no cover - viz extra / render guard
        logger.warning("exposure dashboard: render skipped (%s)", exc)


# ---------------------------------------------------------------------------
# End-to-end: drive hzrd hazards, then decorate with risk
# ---------------------------------------------------------------------------
def run_state(
    state_code: str,
    *,
    days: int = 365,
    end_date: datetime.date | None = None,
    h3_resolution: int | None = None,
    max_cells: int | None = None,
    cache: SourceCache | None = None,
    output_dir: Path = Path("out"),
    adapter: str = "mock",
    market_iso: str | None = None,
    render: bool = True,
) -> Path:
    """Run hzrd hazards for a state, then the full rsk risk chain over them.

    Returns the state output directory (``output_dir/<STATE>``).
    """
    state = bbox_for_state(state_code)
    end = end_date or datetime.date(2020, 12, 31)
    start = end - datetime.timedelta(days=days - 1)
    h3res = h3_resolution or recommend_h3_resolution(state)
    cache = cache or SourceCache(default_cache_dir())
    out = output_dir / state.code

    # 1) hzrd produces gold hazard parquet (no L4 flags — rsk does the risk chain).
    run_one_state(
        state,
        start=start,
        end=end,
        h3_resolution=h3res,
        cache=cache,
        output_dir=output_dir,
        max_cells=max_cells,
        render_viz=False,
    )

    # 2) read gold hazards back.
    golds: dict[str, pd.DataFrame] = {}
    for hazard, _col in HAZARD_PIPELINES:
        p = out / f"{hazard}.parquet"
        if p.exists():
            golds[hazard] = pd.read_parquet(p)

    # 3) risk-decoration chain.
    registry, xref = _build_asset_registry(state, h3res, cache, out)
    _decorate_with_assets(golds, xref, out)
    impacts = _decorate_with_impact(golds, registry, xref, out)
    _decorate_with_consequence(impacts, registry, out, adapter=adapter)
    _decorate_with_market(impacts, registry, out, iso=market_iso, start=start, end=end)
    _decorate_with_actuarial(impacts, registry, out)
    if render:
        _render_exposure_dashboard(out)
    logger.info("rsk: done. outputs at %s", out.resolve())
    return out
