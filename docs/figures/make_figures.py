"""Regenerate every figure in the documentation.

    python docs/figures/make_figures.py

Each figure is written twice, once for a light background and once for a dark
one, because GitHub renders markdown in whichever theme the reader chose. The
markdown embeds them behind a ``<picture>`` element so the browser picks.

Every number plotted is computed by calling the library, never transcribed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Deterministic element ids: without a fixed salt matplotlib derives SVG clip
# and glyph ids from a per-process random value, so identical figures differ
# byte-for-byte on every run.
matplotlib.rcParams["svg.hashsalt"] = "rsk-docs"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).parent

THEME = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#e1e0d9",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "grid": "#2c2c2a",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
    },
}


def styled(mode, figsize=(7.2, 4.0), nrows=1, ncols=1, **kw):
    t = THEME[mode]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=t["surface"], **kw)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(t["surface"])
        ax.grid(True, color=t["grid"], linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=3)
        ax.xaxis.label.set_color(t["ink2"])
        ax.yaxis.label.set_color(t["ink2"])
    return fig, axes, t


def save(fig, name, mode):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}-{mode}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def title(ax, text, t):
    ax.set_title(text, color=t["ink"], fontsize=11, loc="left", pad=10)


def legend(ax, t, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for text in leg.get_texts():
        text.set_color(t["ink2"])


from rsk.allocation import kernels as alloc  # noqa: E402
from rsk.dependence import kernels as dep  # noqa: E402
from rsk.fragility import kernels as frag  # noqa: E402
from rsk.loss import kernels as loss  # noqa: E402
from rsk.metrics import kernels as met  # noqa: E402
from rsk.uq import kernels as uq  # noqa: E402

N_ASSETS = 40


def portfolio(n_sims=20_000, seed=0, df=4.0, correlate=True):
    rng = np.random.default_rng(seed)
    hazard = rng.uniform(0.0, 1.0, N_ASSETS)
    p_out = frag.outage_probability(hazard, median=0.55, beta=0.45)
    freq = loss.annual_event_frequency(p_out, days_per_year=365.0, cap=52.0)
    capacity = rng.uniform(5.0, 60.0, N_ASSETS)
    asset = loss.simulate_annual_losses(
        frequency=freq,
        capacity_mw=capacity,
        n_sims=n_sims,
        lmp_usd_mwh=np.full(N_ASSETS, 45.0),
        restoration_median_h=6.0,
        restoration_beta=0.7,
        restoration_max_h=72.0,
        repair_fixed_usd=15_000.0,
        repair_per_mw_usd=9_000.0,
        include_lost_revenue=True,
        include_repair_cost=True,
        rng=rng,
        severity_cov=0.3,
    )
    if not correlate:
        return asset, capacity, hazard
    lats = 41.5 + rng.normal(0, 0.4, N_ASSETS)
    lons = -71.5 + rng.normal(0, 0.4, N_ASSETS)
    corr = dep.spatial_correlation(lats, lons, length_km=75.0)
    return dep.t_copula_reorder(asset, corr, rng, df=df), capacity, hazard


# ---------------------------------------------------------------------------
# 1. Fragility is a two-parameter family
# ---------------------------------------------------------------------------
def fig_fragility(mode):
    index = np.linspace(0.0, 1.0, 200)
    fig, axes, t = styled(mode, figsize=(7.2, 3.6), ncols=2)
    left, right = axes

    for median, colour in ((0.35, t["s1"]), (0.55, t["s2"]), (0.75, t["s3"])):
        left.plot(
            index, frag.outage_probability(index, median=median, beta=0.45), color=colour, linewidth=2.0
        )
        left.annotate(
            f"median {median}",
            xy=(median, 0.5),
            xytext=(6, -14),
            textcoords="offset points",
            color=colour,
            fontsize=9,
            fontweight="bold",
        )
    left.axhline(0.5, color=t["ink2"], linewidth=1.0, linestyle=":")
    left.set_xlabel("hazard index")
    left.set_ylabel("failure probability")
    title(left, "Median shifts the curve", t)

    for beta, colour in ((0.25, t["s1"]), (0.45, t["s2"]), (0.80, t["s3"])):
        right.plot(index, frag.outage_probability(index, median=0.55, beta=beta), color=colour, linewidth=2.0)
        right.annotate(
            f"β {beta}",
            xy=(0.9, float(frag.outage_probability(np.array([0.9]), 0.55, beta)[0])),
            xytext=(4, -4),
            textcoords="offset points",
            color=colour,
            fontsize=9,
            fontweight="bold",
        )
    right.set_xlabel("hazard index")
    title(right, "Beta sets how sharply it turns", t)
    save(fig, "fragility", mode)


# ---------------------------------------------------------------------------
# 2. Dependence moves the tail, not the mean
# ---------------------------------------------------------------------------
def fig_exceedance(mode):
    rng = np.random.default_rng(0)
    asset, _, _ = portfolio(correlate=False)
    lats = 41.5 + rng.normal(0, 0.4, N_ASSETS)
    lons = -71.5 + rng.normal(0, 0.4, N_ASSETS)
    corr = dep.spatial_correlation(lats, lons, length_km=75.0)

    variants = {
        "independent": asset.sum(axis=1),
        "Gaussian copula": dep.gaussian_copula_reorder(asset, corr, rng).sum(axis=1),
        "t copula (ν=4)": dep.t_copula_reorder(asset, corr, rng, df=4.0).sum(axis=1),
    }

    fig, ax, t = styled(mode)
    for (label, sample), colour in zip(variants.items(), (t["s3"], t["s2"], t["s1"]), strict=True):
        losses, probs = met.exceedance_curve(sample)
        ax.plot(losses / 1e6, probs, color=colour, linewidth=2.0)
        ax.annotate(
            label,
            xy=(losses[len(losses) // 12] / 1e6, probs[len(probs) // 12]),
            xytext=(8, 4),
            textcoords="offset points",
            color=colour,
            fontsize=10,
            fontweight="bold",
        )
    ax.set_yscale("log")
    ax.set_xlabel("annual loss (USD millions)")
    ax.set_ylabel("probability of exceedance")
    aal = {k: met.aal(v) for k, v in variants.items()}
    spread = max(aal.values()) / min(aal.values()) - 1
    title(ax, f"Identical marginals, identical AAL to {spread:.1%} — only the tail moves", t)
    save(fig, "exceedance-curve", mode)


# ---------------------------------------------------------------------------
# 3. Attribution is what makes a tail number actionable
# ---------------------------------------------------------------------------
def fig_allocation(mode):
    asset, capacity, hazard = portfolio()
    contrib = alloc.euler_tvar_allocation(asset, 0.99)
    order = np.argsort(contrib)[::-1]
    top = order[:12]

    fig, ax, t = styled(mode, figsize=(7.2, 4.4))
    colours = [t["s1"] if hazard[i] > 0.6 else t["s3"] for i in top]
    ax.barh(np.arange(len(top)), contrib[top] / 1e6, color=colours, linewidth=0, height=0.68)
    for j, i in enumerate(top):
        ax.annotate(
            f"{capacity[i]:.0f} MW · hazard {hazard[i]:.2f}",
            xy=(contrib[i] / 1e6, j),
            xytext=(6, -3),
            textcoords="offset points",
            color=t["ink2"],
            fontsize=8,
        )
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels([f"asset {i}" for i in top], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, contrib[top].max() / 1e6 * 1.45)
    ax.set_xlabel("contribution to 99% TVaR (USD millions)")
    share = contrib[top].sum() / contrib.sum()
    title(ax, f"Twelve of forty assets carry {share:.0%} of the tail", t)
    save(fig, "allocation", mode)


# ---------------------------------------------------------------------------
# 4. What the simulation actually knows
# ---------------------------------------------------------------------------
def fig_convergence(mode):
    rng = np.random.default_rng(3)
    sizes = [500, 1000, 2000, 5000, 10_000, 20_000, 50_000]
    aal_mid, aal_lo, aal_hi = [], [], []
    tv_mid, tv_lo, tv_hi = [], [], []
    for n in sizes:
        sample, _, _ = portfolio(n_sims=n, seed=3)
        total = sample.sum(axis=1)
        lo, mid, hi = uq.bootstrap_ci(total, met.aal, n_boot=200, alpha=0.05, rng=rng)
        aal_mid.append(mid / 1e6)
        aal_lo.append(lo / 1e6)
        aal_hi.append(hi / 1e6)
        lo, mid, hi = uq.bootstrap_ci(
            total, lambda s: met.tail_value_at_risk(s, 0.99), n_boot=200, alpha=0.05, rng=rng
        )
        tv_mid.append(mid / 1e6)
        tv_lo.append(lo / 1e6)
        tv_hi.append(hi / 1e6)

    fig, axes, t = styled(mode, figsize=(7.2, 3.6), ncols=2, sharex=True)
    for ax, mid, lo, hi, colour, label in (
        (axes[0], aal_mid, aal_lo, aal_hi, t["s3"], "AAL"),
        (axes[1], tv_mid, tv_lo, tv_hi, t["s1"], "99% TVaR"),
    ):
        ax.fill_between(sizes, lo, hi, color=colour, alpha=0.22, linewidth=0)
        ax.plot(sizes, mid, color=colour, linewidth=2.0, marker="o", markersize=4)
        ax.set_xscale("log")
        ax.set_xlabel("simulated years")
        title(ax, f"{label}, 95% bootstrap interval", t)
    axes[0].set_ylabel("USD millions")
    save(fig, "convergence", mode)


FIGURES = {
    "fragility": fig_fragility,
    "exceedance-curve": fig_exceedance,
    "allocation": fig_allocation,
    "convergence": fig_convergence,
}


def main():
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
