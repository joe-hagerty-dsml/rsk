# User guide

The risk chain stage by stage. Mathematics is in [theory.md](theory.md).

---

## 1. The chain

```
hzrd indices ──> assets ──> fragility ──> loss ──> dependence ──> metrics
                                                        │             │
                                                   uq, calibration    ├─> capital
                                                                      └─> allocation
```

Each stage is a package exposing `kernels` (pure functions), `config` (typed
parameters), `contracts` (data shapes) and `pipeline` (the driver). Work at
the kernel level when analyzing; use the pipelines when running a territory.

---

## 2. Assets

```python
from rsk.assets import pipeline as assets
```

Assets are snapped to the hazard grid and inherit each cell's time series.
Snapping carries a **confidence** that propagates downstream — a
low-confidence placement should widen the answer, not quietly assert a precise
one. Registries supported out of the box include HIFLD and GPPD.

---

## 3. Fragility

```python
from rsk.fragility import kernels as frag

p_out  = frag.outage_probability(hazard_index, median=0.55, beta=0.45)
piece  = frag.piecewise_response(hazard_index, xs=[0.0, 0.4, 0.8, 1.0],
                                                ys=[0.0, 0.05, 0.4, 0.9])
derate = frag.derate_fraction(hazard_index, xs=[0.0, 0.5, 1.0], ys=[0.0, 0.1, 0.5])
```

`outage_probability` is a lognormal fragility parameterized by its **median**
(the index at which failure probability is 50%) and **beta** (log-standard
deviation, the dispersion). This is the standard form in seismic and
catastrophe fragility work, which makes published curves directly reusable.

Use `piecewise_response` when the evidence is code thresholds or inspection
practice. Forcing a smooth curve through three breakpoints adds precision that
is not in the data.

---

## 4. Loss

```python
from rsk.loss import kernels as loss

freq = loss.annual_event_frequency(p_out, days_per_year=365.0, cap=52.0)

asset_losses = loss.simulate_annual_losses(
    frequency=freq,                 # (n_assets,) events per year
    capacity_mw=capacity_mw,
    n_sims=20_000,
    lmp_usd_mwh=lmp,
    restoration_median_h=6.0,       # duration: lognormal, capped
    restoration_beta=0.7,
    restoration_max_h=72.0,
    repair_fixed_usd=15_000.0,      # cost: fixed + per-MW
    repair_per_mw_usd=9_000.0,
    include_lost_revenue=True,      # the two consequence channels,
    include_repair_cost=True,       # toggled independently
    rng=rng,
    severity_cov=0.3,               # extra severity dispersion
)   # -> (n_sims, n_assets)
```

Severity is **constructed**, not assumed: restoration duration times capacity
times price gives lost revenue, and the repair structure gives direct cost.
The two channels toggle separately because they are often owned by different
budgets, and `cap` bounds the frequency so a saturated hazard index cannot
imply weekly failures.

---

## 5. Dependence

```python
from rsk.dependence import kernels as dep

d    = dep.haversine_km(lat1, lon1, lat2, lon2)              # great-circle km
corr = dep.spatial_correlation(lats, lons, length_km=75.0)   # (n, n) matrix
corr = dep.flat_correlation(n_assets, 0.3)                   # constant-rho check

joint = dep.gaussian_copula_reorder(asset_losses, corr, rng)
joint = dep.t_copula_reorder(asset_losses, corr, rng, df=4.0)
```

`spatial_correlation` takes coordinates and returns the matrix directly — it
computes the distances itself. Measured on a 40-asset synthetic portfolio,
moving from independence to a $t_4$ copula raised 99% TVaR by **19%**, with
every marginal unchanged.

Reordering preserves the marginals exactly and imposes only the dependence
structure. State which copula you used when reporting a tail number: it is a
modeling choice with more influence on the result than most parameters.

---

## 6. Metrics

```python
from rsk.metrics import kernels as m

m.aal(portfolio)
m.return_period_loss(portfolio, np.array([10.0, 100.0, 250.0]))   # vectorized
m.pml(portfolio, return_period=250.0)
m.value_at_risk(portfolio, 0.99)
m.tail_value_at_risk(portfolio, 0.99)
losses, probs = m.exceedance_curve(portfolio, n_points=200)
```

`return_period_loss` takes an **array** of return periods and returns one loss
each, so a full table is one call.

The exceedance curve is the honest summary — a single return-period number is
one point on it, and which point you quote is a choice.

---

## 7. Capital and allocation

```python
from rsk.capital import kernels as cap
from rsk.allocation import kernels as alloc

ec = cap.economic_capital(portfolio, 0.99, method="tvar")   # or method="var"
charge = cap.capital_charge(ec, cost_of_capital=0.08)

contrib = alloc.euler_tvar_allocation(asset_losses, alpha=0.99)   # (n_assets,)
assert abs(contrib.sum() - m.tail_value_at_risk(portfolio, 0.99)) < 1e-6

marginal = alloc.analytical_marginal_aal(                  # closed form, no simulation
    frequency=freq, capacity_mw=capacity_mw, lmp_usd_mwh=lmp,
    e_duration_h=6.0, repair_per_mw_usd=9_000.0,
    include_lost_revenue=True, include_repair_cost=True,
)   # -> dict of per-asset marginals
```

The allocation takes the **per-asset sample matrix**, not separate asset and
portfolio arguments — it sums the rows itself, which is what guarantees the
contributions reconcile to the portfolio measure exactly.

Euler contributions satisfy **full allocation** — they sum to the portfolio
measure exactly, which is what makes them defensible in a capital argument.

---

## 8. Uncertainty quantification

```python
from rsk.uq import kernels as uq

uq.mc_standard_error(portfolio)
lo, mid, hi = uq.bootstrap_ci(portfolio, m.aal, n_boot=500, alpha=0.05, rng=rng)
first, total = uq.sobol_indices(model, bounds, n_base=4096, rng=rng)
```

Report tail metrics with intervals. A 1-in-250 estimate from 10,000 simulated
years rests on about 40 observations, and the point estimate alone overstates
what the simulation knows.

A large gap between first-order and total Sobol indices means a factor matters
through interaction — the thing one-at-a-time sensitivity analysis cannot see.

---

## 9. Calibration

```python
from rsk.calibration import kernels as cal

lam       = cal.fit_poisson_rate(n_events=37, exposure_years=5.0)
mu, sigma = cal.fit_lognormal(observed_severities)
phi       = cal.poisson_dispersion(observed_counts, rate=lam)   # >> 1 rejects Poisson
```

If `poisson_dispersion` is far above 1, the counts are overdispersed —
usually because events cluster within storms. The honest fix is a negative
binomial frequency or an explicit clustering model, not a wider severity
distribution.

---

## 10. Reliability and market exposure

```python
from rsk.price_risk import kernels as pr
from rsk.reliability import kernels as rel

unserved = rel.unserved_energy_mwh(load_not_served_mw=np.array([12.0, 30.0]), hours=4.0)
rel.reliability_cost(unserved, voll_usd_mwh=9_000.0)

lmp = pr.simulate_lmp(mean_usd_mwh=42.0, log_sigma=0.35, n_sims=20_000, rng=rng)
revenue = pr.annual_revenue(capacity_mw=100.0, capacity_factor=0.38,
                            hours=8760.0, lmp_samples=lmp)

expected, downside, at_risk = pr.revenue_at_risk(revenue, 0.05)
# $13,995,043 expected, $7,455,535 at the 5th percentile, $6,539,508 at risk
```

> **`alpha` here is the downside quantile, not a confidence level.** Pass
> `0.05` for a 5th-percentile downside. Passing `0.95` asks for the *upside*
> scenario, the shortfall clamps at zero, and you get `at_risk = $0` with no
> error — the one genuinely surprising signature in the library.

Valuing unserved energy at the cost of lost load is what lets reliability
enter an economic comparison at all; without it, reliability improvements have
benefits that cannot be weighed against their cost.

---

## 11. Network adapters

```python
from rsk.adapters.power import pandapower   # optional extra: pip install '.[sim-power]'
```

Adapters are imported lazily, so the core package installs without
`pandapower`, `gridstatus` or `dash`.

---

## 12. Maps

Requires the `maps` extra (`pip install '.[maps]'`), which pulls in
[`plat`](https://github.com/joe-hagerty-dsml/plat):

```python
from rsk.viz.plat_maps import contribution_map, hazard_exposure_map

contribution_map(registry, contributions, alpha=0.99, top_n=200,
                 save_path="contributions.html")

hazard_exposure_map(hazard_cells, registry, value_col="hazard_index",
                    contributions=contributions, save_path="exposure.html")
```

`contribution_map` takes the output of
`allocation.kernels.euler_tvar_allocation`, which sums **exactly** to the
portfolio measure — so the map is an exact decomposition of tail risk across
assets rather than an indicative one. Marker area carries magnitude and the
color ramp carries it a second time, because a size difference alone is hard
to read across a sparse map.

`hazard_exposure_map` is the join the two libraries exist to make: `hzrd`
produces the hexes, `rsk` produces the consequence, and seeing them together
is the only practical way to sanity-check a fragility assumption. **An asset
carrying a large contribution in a low-hazard cell is either mis-snapped or
genuinely fragile**, and that distinction is invisible in a table.

Both return an unrendered `plat.Map`, so layers, palette and renderer can be
changed before saving. `plat_available()` reports whether the extra is
installed, for code that should degrade rather than raise.

---

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Tail looks implausibly thin | Assets treated as independent | Apply a copula; consider $t$ over Gaussian |
| Contributions do not sum to the total | Not an Euler allocation | Use `euler_tvar_allocation` |
| Return-period loss unstable between runs | Too few simulated years | Check `mc_standard_error`; raise `LossConfig.n_sims` |
| Poisson fit looks poor | Overdispersed, clustered events | Check `poisson_dispersion`; model clustering |
| VaR lower than expected losses above it | VaR is blind beyond the quantile | Report TVaR |
| Import error for `pandapower`/`dash` | Optional extras not installed | `pip install '.[sim-power]'` or `'.[dashboard]'` |
| `revenue_at_risk` returns 0 | `alpha` is a downside quantile | Pass `0.05`, not `0.95` |
| `ModuleNotFoundError: hazard_platform` | hzrd not installed | `pip install -e ../hzrd` first |
| Contribution map looks empty | Registry rows lack coordinates | Check `lat_col`/`lon_col`; assets without a position cannot be drawn |
| A large contribution sits in a low-hazard cell | Mis-snapped asset, or genuinely fragile | `hazard_exposure_map` is what makes the two cases distinguishable |
| `ImportError` from `rsk.viz.plat_maps` | Mapping extra not installed | `pip install '.[maps]'`, or gate on `plat_available()` |
