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
the kernel level when analysing; use the pipelines when running a territory.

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

p_out = frag.outage_probability(hazard_index, params)
derate = frag.derate_fraction(hazard_index, params)
reduced = frag.flow_reduction(hazard_index, params)
piece = frag.piecewise_response(hazard_index, breakpoints, values)
```

Use `piecewise_response` when the evidence is code thresholds or inspection
practice. Forcing a smooth curve through three breakpoints adds precision that
is not in the data.

---

## 4. Loss

```python
from rsk.loss import kernels as loss

lam = loss.annual_event_frequency(hazard_series, fragility_params)
annual = loss.simulate_annual_losses(
    frequency=lam, severity_mu=13.0, severity_sigma=1.1, n_years=10_000, rng=rng
)
```

Compound Poisson: Poisson event counts, lognormal severities, summed per year.
Frequency is derived from the hazard series through fragility, so a severe
year produces more events — the model responds to climate rather than to a
long-run average.

---

## 5. Dependence

```python
from rsk.dependence import kernels as dep

d = dep.haversine_km(lat1, lon1, lat2, lon2)
rho = dep.spatial_correlation(d, length_scale_km=75.0)      # exp(-d/l)
rho = dep.flat_correlation(n_assets, 0.3)                    # sanity check

joint = dep.gaussian_copula_reorder(marginals, rho)          # no tail dependence
joint = dep.t_copula_reorder(marginals, rho, df=4)           # tail dependence
```

Reordering preserves the marginals exactly and imposes only the dependence
structure. State which copula you used when reporting a tail number: it is a
modelling choice with more influence on the result than most parameters.

---

## 6. Metrics

```python
from rsk.metrics import kernels as m

m.aal(annual)                              # expected annual loss
m.return_period_loss(annual, 100)          # 1-in-100 year loss
m.pml(annual, return_period=250)
m.value_at_risk(annual, 0.99)
m.tail_value_at_risk(annual, 0.99)
losses, probs = m.exceedance_curve(annual)
```

The exceedance curve is the honest summary — a single return-period number is
one point on it, and which point you quote is a choice.

---

## 7. Capital and allocation

```python
from rsk.capital import kernels as cap
from rsk.allocation import kernels as alloc

ec = cap.economic_capital(annual, alpha=0.99)        # TVaR - AAL
charge = cap.capital_charge(ec, cost_of_capital=0.08)

contrib = alloc.euler_tvar_allocation(asset_losses, portfolio_losses, alpha=0.99)
assert abs(contrib.sum() - m.tail_value_at_risk(portfolio_losses, 0.99)) < 1e-6
marginal = alloc.analytical_marginal_aal(...)         # closed form, no simulation
```

Euler contributions satisfy **full allocation** — they sum to the portfolio
measure exactly, which is what makes them defensible in a capital argument.

---

## 8. Uncertainty quantification

```python
from rsk.uq import kernels as uq

uq.mc_standard_error(annual)                  # is the simulation converged?
uq.bootstrap_ci(annual, statistic=m.aal, alpha=0.05)
first, total = uq.sobol_indices(model, bounds, n_samples=4096)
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

lam = cal.fit_poisson_rate(observed_counts)
mu, sigma = cal.fit_lognormal(observed_severities)
phi = cal.poisson_dispersion(observed_counts)      # >> 1 rejects Poisson
```

If `poisson_dispersion` is far above 1, the counts are overdispersed —
usually because events cluster within storms. The honest fix is a negative
binomial frequency or an explicit clustering model, not a wider severity
distribution.

---

## 10. Reliability and market exposure

```python
from rsk.reliability import kernels as rel
from rsk.price_risk import kernels as pr

rel.unserved_energy_mwh(outage_hours, load_mw)
rel.reliability_cost(unserved_mwh, voll=9_000.0)     # value of lost load

lmp = pr.simulate_lmp(...)
pr.revenue_at_risk(pr.annual_revenue(lmp, generation), alpha=0.95)
```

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

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Tail looks implausibly thin | Assets treated as independent | Apply a copula; consider $t$ over Gaussian |
| Contributions do not sum to the total | Not an Euler allocation | Use `euler_tvar_allocation` |
| Return-period loss unstable between runs | Too few simulated years | Check `mc_standard_error`; raise `n_years` |
| Poisson fit looks poor | Overdispersed, clustered events | Check `poisson_dispersion`; model clustering |
| VaR lower than expected losses above it | VaR is blind beyond the quantile | Report TVaR |
| Import error for `pandapower`/`dash` | Optional extras not installed | `pip install '.[sim-power]'` or `'.[dashboard]'` |
