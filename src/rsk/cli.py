"""Command-line interface for rsk."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(package_name="rsk")
def main() -> None:
    """rsk — actuarial & probabilistic risk for energy infrastructure (on hzrd)."""


@main.command("run")
@click.option("--state", required=True, help="State code, e.g. RI.")
@click.option("--days", type=int, default=365)
@click.option("--h3-resolution", type=int, default=None)
@click.option("--max-cells", type=int, default=None, help="Cap grid for smoke tests.")
@click.option(
    "--adapter",
    type=click.Choice(["mock", "pandapower", "gas"]),
    default="mock",
    help="Network sim adapter for consequence.",
)
@click.option("--market-iso", default=None, help="ISO for live LMPs (needs market extra).")
@click.option("--output-dir", type=click.Path(), default="out")
@click.option("--no-render", is_flag=True, default=False)
def run(
    state: str,
    days: int,
    h3_resolution: int | None,
    max_cells: int | None,
    adapter: str,
    market_iso: str | None,
    output_dir: str,
    no_render: bool,
) -> None:
    """Drive hzrd hazards for a state, then the full rsk risk chain."""
    from rsk.orchestration.runner import run_state

    out = run_state(
        state,
        days=days,
        h3_resolution=h3_resolution,
        max_cells=max_cells,
        adapter=adapter,
        market_iso=market_iso,
        output_dir=Path(output_dir),
        render=not no_render,
    )
    click.echo(f"rsk run complete -> {out}")


@main.group()
def assets() -> None:
    """Energy-asset registry: ingest assets and snap them to the H3 grid."""


@assets.command("ingest")
@click.option("--state", required=True, help="State code, e.g. RI.")
@click.option(
    "--asset-config",
    type=click.Path(exists=True),
    default=None,
    help="Optional configs/assets/*.yaml; defaults used when omitted.",
)
@click.option("--h3-resolution", type=int, default=None)
@click.option("--output-dir", type=click.Path(), default="out")
def assets_ingest(
    state: str,
    asset_config: str | None,
    h3_resolution: int | None,
    output_dir: str,
) -> None:
    """Ingest energy assets for a state and write registry + xref parquet."""
    from hazard_platform.orchestration.state_bbox import (
        bbox_for_state,
        recommend_h3_resolution,
    )
    from rsk.assets.pipeline import AssetRegistryPipeline
    from rsk.config.loader import load_asset_config

    bbox = bbox_for_state(state)
    config = load_asset_config(asset_config) if asset_config else None
    res = h3_resolution or recommend_h3_resolution(bbox)
    if config is None:
        from rsk.assets.config import AssetRegistryConfig

        config = AssetRegistryConfig(h3_resolution=res, download_sources=True)
    else:
        config = config.model_copy(update={"h3_resolution": res})

    tables = AssetRegistryPipeline(config=config).run(bbox=bbox)
    out_dir = Path(output_dir) / bbox.code / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    click.echo(
        f"{len(tables['asset_registry'])} assets, "
        f"{len(tables['asset_h3_xref'])} asset/cell pairs -> {out_dir}"
    )


@main.group()
def impact() -> None:
    """Asset impact: map inherited hazard indices to outage/derate/flow."""


@impact.command("compute")
@click.option("--registry", type=click.Path(exists=True), required=True)
@click.option("--asset-hazard", type=click.Path(exists=True), required=True)
@click.option("--hazard", required=True, help="Hazard key, e.g. wind.")
@click.option("--index-col", default="asset_hazard_index")
@click.option("--fragility-config", type=click.Path(exists=True), default=None)
@click.option("--output", type=click.Path(), required=True)
def impact_compute(
    registry: str,
    asset_hazard: str,
    hazard: str,
    index_col: str,
    fragility_config: str | None,
    output: str,
) -> None:
    """Compute asset impact for one hazard from existing parquet inputs."""
    import pandas as pd

    from rsk.config.loader import load_fragility_config
    from rsk.fragility.pipeline import FragilityPipeline

    config = load_fragility_config(fragility_config) if fragility_config else None
    out = FragilityPipeline(config=config).run(
        pd.read_parquet(asset_hazard),
        pd.read_parquet(registry),
        hazard=hazard,
        index_col=index_col,
    )
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    click.echo(f"{len(out)} asset-days -> {out_path}")


@main.group()
def sim() -> None:
    """Network simulation: drive a power/gas adapter from asset impacts."""


@sim.command("run")
@click.option("--registry", type=click.Path(exists=True), required=True)
@click.option("--impact", "impact_path", type=click.Path(exists=True), required=True)
@click.option("--adapter", type=click.Choice(["mock", "pandapower", "gas"]), default="mock")
@click.option("--hazard", default=None)
@click.option("--output", type=click.Path(), required=True)
def sim_run(
    registry: str,
    impact_path: str,
    adapter: str,
    hazard: str | None,
    output: str,
) -> None:
    """Compute network consequence (load-not-served, line loading) from impacts."""
    import pandas as pd

    if adapter == "pandapower":
        from rsk.adapters.power.pandapower import PandapowerAdapter

        sim_adapter = PandapowerAdapter()
    elif adapter == "gas":
        from rsk.adapters import GasFlowAdapter

        sim_adapter = GasFlowAdapter()
    else:
        from rsk.adapters import MockSimAdapter

        sim_adapter = MockSimAdapter()

    out = sim_adapter.run(pd.read_parquet(registry), pd.read_parquet(impact_path), hazard=hazard)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    click.echo(f"{len(out)} snapshots ({adapter}) -> {out_path}")


@main.group()
def market() -> None:
    """Economic exposure: value asset impact at market prices."""


@market.command("expose")
@click.option("--registry", type=click.Path(exists=True), required=True)
@click.option("--impact", "impact_path", type=click.Path(exists=True), required=True)
@click.option("--lmp", "lmp_path", type=click.Path(exists=True), default=None)
@click.option("--market-config", type=click.Path(exists=True), default=None)
@click.option("--output", type=click.Path(), required=True)
def market_expose(
    registry: str,
    impact_path: str,
    lmp_path: str | None,
    market_config: str | None,
    output: str,
) -> None:
    """Compute dollar-risk + reliability exposure from asset impact."""
    import pandas as pd

    from rsk.config.loader import load_market_config
    from rsk.market.lmp import FrameLMPProvider
    from rsk.market.pipeline import MarketExposurePipeline

    config = load_market_config(market_config) if market_config else None
    provider = FrameLMPProvider(pd.read_parquet(lmp_path)) if lmp_path else None
    out = MarketExposurePipeline(config=config).run(
        pd.read_parquet(impact_path),
        pd.read_parquet(registry),
        lmp_provider=provider,
    )
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    total = float(out["dollar_risk"].sum()) if not out.empty else 0.0
    click.echo(f"{len(out)} asset-days, ${total:,.0f} at risk -> {out_path}")


@main.group()
def loss() -> None:
    """Actuarial loss: frequency×severity distributions + EP/PML/VaR metrics."""


@loss.command("compute")
@click.option("--registry", type=click.Path(exists=True), required=True)
@click.option(
    "--impact",
    "impact_path",
    type=click.Path(exists=True),
    required=True,
    help="impact.asset_impact parquet (may span hazards).",
)
@click.option(
    "--market",
    "market_path",
    type=click.Path(exists=True),
    default=None,
    help="Optional market parquet for per-asset LMP.",
)
@click.option("--n-sims", type=int, default=10000)
@click.option("--output-dir", type=click.Path(), default="out/loss_run")
def loss_compute(
    registry: str,
    impact_path: str,
    market_path: str | None,
    n_sims: int,
    output_dir: str,
) -> None:
    """Compute the full actuarial chain (loss → dependence → metrics + capital)."""
    import pandas as pd

    from rsk.capital.pipeline import CapitalPipeline
    from rsk.dependence.pipeline import DependencePipeline
    from rsk.loss.config import LossConfig
    from rsk.loss.pipeline import LossPipeline
    from rsk.metrics.pipeline import MetricsPipeline

    reg = pd.read_parquet(registry)
    impact = pd.read_parquet(impact_path)
    market = pd.read_parquet(market_path) if market_path else None

    loss = LossPipeline(LossConfig(n_sims=n_sims)).run(impact, reg, market=market)
    dep = DependencePipeline().run(loss, reg)
    samples = dep.portfolio_samples if dep.portfolio_samples.size else loss.portfolio_samples
    metrics = MetricsPipeline().run(samples)
    capital = CapitalPipeline().run(samples)

    out = Path(output_dir)
    for sub, name, df in [
        ("loss", "asset_loss", loss.asset_loss),
        ("loss", "portfolio_loss", loss.portfolio_loss),
        ("dependence", "tail_comparison", dep.tail_comparison),
        ("metrics", "ep_curve", metrics.ep_curve),
        ("metrics", "summary", metrics.summary),
        ("capital", "summary", capital.summary),
    ]:
        (out / sub).mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / sub / f"{name}.parquet", index=False)

    v, c = metrics.values, capital.values
    click.echo(
        f"AAL ${v['AAL']:,.0f} · PML250 ${v['PML_250']:,.0f} · "
        f"TVaR99 ${v.get('TVaR_0.99', 0):,.0f} · SCR ${c['solvency_capital_requirement']:,.0f} "
        f"-> {out}"
    )


@main.group()
def uq() -> None:
    """Uncertainty & sensitivity: convergence CIs, tornado, Sobol indices."""


@uq.command("sensitivity")
@click.option("--registry", type=click.Path(exists=True), required=True)
@click.option("--impact", "impact_path", type=click.Path(exists=True), required=True)
@click.option("--metric", default="PML_250", help="Target metric (PML_250/AAL/VaR_0.99).")
@click.option("--sobol-n", type=int, default=64, help="Saltelli base samples.")
@click.option("--output-dir", type=click.Path(), default="out/uq_run")
def uq_sensitivity(
    registry: str,
    impact_path: str,
    metric: str,
    sobol_n: int,
    output_dir: str,
) -> None:
    """Run convergence + tornado + Sobol sensitivity of the loss model."""
    import pandas as pd

    from rsk.uq.config import UQConfig
    from rsk.uq.pipeline import UQPipeline

    res = UQPipeline(UQConfig(metric=metric, sobol_n_base=sobol_n)).run(
        pd.read_parquet(impact_path),
        pd.read_parquet(registry),
    )
    out = Path(output_dir) / "uq"
    out.mkdir(parents=True, exist_ok=True)
    res.convergence.to_parquet(out / "convergence.parquet", index=False)
    res.sensitivity.to_parquet(out / "sensitivity.parquet", index=False)
    res.sobol.to_parquet(out / "sobol.parquet", index=False)
    v = res.values
    click.echo(
        f"{v['metric']} ${v['point']:,.0f} (CI ${v['ci_low']:,.0f}–${v['ci_high']:,.0f}) "
        f"· top driver: {v['top_driver']} -> {out}"
    )


@main.group()
def allocation() -> None:
    """Rate-making: Euler capital allocation + per-asset technical rates."""


@allocation.command("rates")
@click.option("--registry", type=click.Path(exists=True), required=True)
@click.option("--impact", "impact_path", type=click.Path(exists=True), required=True)
@click.option("--market", "market_path", type=click.Path(exists=True), default=None)
@click.option("--n-sims", type=int, default=20000)
@click.option("--cost-of-capital", type=float, default=0.08)
@click.option("--output-dir", type=click.Path(), default="out/rates_run")
def allocation_rates(
    registry: str,
    impact_path: str,
    market_path: str | None,
    n_sims: int,
    cost_of_capital: float,
    output_dir: str,
) -> None:
    """Compute per-asset technical rates + coherent capital allocation."""
    import pandas as pd

    from rsk.allocation.config import AllocationConfig
    from rsk.allocation.pipeline import AllocationPipeline
    from rsk.dependence.pipeline import DependencePipeline
    from rsk.loss.config import LossConfig
    from rsk.loss.pipeline import LossPipeline

    reg = pd.read_parquet(registry)
    impact = pd.read_parquet(impact_path)
    market = pd.read_parquet(market_path) if market_path else None

    lc = LossConfig(n_sims=n_sims)
    loss = LossPipeline(lc).run(impact, reg, market=market)
    dep = DependencePipeline().run(loss, reg)
    res = AllocationPipeline(AllocationConfig(cost_of_capital=cost_of_capital)).run(
        loss,
        reg,
        loss_config=lc,
        market=market,
        asset_samples=dep.asset_samples,
    )
    out = Path(output_dir) / "allocation"
    out.mkdir(parents=True, exist_ok=True)
    res.asset_rate.to_parquet(out / "asset_rate.parquet", index=False)
    res.summary.to_parquet(out / "summary.parquet", index=False)
    v = res.values
    click.echo(
        f"portfolio TVaR ${v['portfolio_tvar']:,.0f} (Euler residual "
        f"${v['euler_residual']:,.2f}) · total technical premium "
        f"${v['total_technical_premium']:,.0f} -> {out}"
    )


@main.group()
def calibrate() -> None:
    """Calibration: fit the loss model's parameters to observed experience."""


@calibrate.command("fit")
@click.option(
    "--events",
    "events_path",
    type=click.Path(exists=True),
    required=True,
    help="Observed-events parquet/CSV (loss_usd, outage_hours per event).",
)
@click.option(
    "--exposure-years", type=float, required=True, help="Total asset-years the events were observed over."
)
@click.option(
    "--impact",
    "impact_path",
    type=click.Path(exists=True),
    default=None,
    help="impact.asset_impact parquet (enables frequency_scale fit).",
)
@click.option("--min-events", type=int, default=5)
@click.option("--output-dir", type=click.Path(), default="out/calibration_run")
def calibrate_fit(
    events_path: str,
    exposure_years: float,
    impact_path: str | None,
    min_events: int,
    output_dir: str,
) -> None:
    """Fit frequency + severity params to observed events; write fitted config + GoF."""
    import json

    import pandas as pd

    from rsk.calibration.config import CalibrationConfig
    from rsk.calibration.pipeline import CalibrationPipeline

    reader = pd.read_parquet if events_path.endswith(".parquet") else pd.read_csv
    events = reader(events_path)
    impact = pd.read_parquet(impact_path) if impact_path else None

    res = CalibrationPipeline(CalibrationConfig(min_events=min_events)).run(
        events,
        exposure_years,
        impact=impact,
    )
    out = Path(output_dir) / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    res.parameters.to_parquet(out / "parameters.parquet", index=False)
    res.fit_report.to_parquet(out / "fit_report.parquet", index=False)
    (out / "fitted_config.json").write_text(res.fitted_config.model_dump_json(indent=2))
    (out / "values.json").write_text(json.dumps(res.values, indent=2, default=float))
    v = res.values
    click.echo(
        f"fit {int(v['n_events'])} events (exposure {exposure_years:g} yr) -> "
        f"freq_scale {v['frequency_scale']:.2f} · median {v['fitted_median_h']:.1f}h "
        f"· beta {v['fitted_beta']:.2f} · sev_cov {v['fitted_severity_cov']:.2f} -> {out}"
    )


@main.group()
def viz() -> None:
    """Visualization: render / serve the exposure dashboard."""


@viz.command("serve")
@click.option("--data-dir", type=click.Path(exists=True), required=True)
@click.option("--host", default="127.0.0.1", help="Bind host (0.0.0.0 in a container).")
@click.option("--port", type=int, default=8050)
@click.option("--debug", is_flag=True, default=False)
def viz_serve(data_dir: str, host: str, port: int, debug: bool) -> None:
    """Launch the interactive Dash exposure dashboard (needs the 'dashboard' extra)."""
    from rsk.viz.dashboard import serve

    serve(data_dir, host=host, port=port, debug=debug)


@viz.command("exposure")
@click.option("--registry", type=click.Path(exists=True), required=True)
@click.option("--impact", "impact_path", type=click.Path(exists=True), required=True)
@click.option("--exposure", "exposure_path", type=click.Path(exists=True), default=None)
@click.option("--consequence", "consequence_path", type=click.Path(exists=True), default=None)
@click.option("--metric", default="load_not_served_mw")
@click.option("--output", type=click.Path(), required=True)
def viz_exposure(
    registry: str,
    impact_path: str,
    exposure_path: str | None,
    consequence_path: str | None,
    metric: str,
    output: str,
) -> None:
    """Render a self-contained HTML exposure dashboard from L4 parquet outputs."""
    import pandas as pd

    from rsk.viz.exposure import exposure_report_html

    html = exposure_report_html(
        pd.read_parquet(registry),
        pd.read_parquet(impact_path),
        exposure=pd.read_parquet(exposure_path) if exposure_path else None,
        consequence=pd.read_parquet(consequence_path) if consequence_path else None,
        consequence_metric=metric,
    )
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    click.echo(f"wrote exposure report -> {out_path}")


if __name__ == "__main__":
    main()
