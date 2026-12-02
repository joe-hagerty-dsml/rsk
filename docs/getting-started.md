# Getting started

From hazard indices to an allocated capital number.

## What this produces

Given hazard indices from [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd)
and an asset inventory, `rsk` produces:

- an **annual loss distribution** for the portfolio,
- **actuarial metrics** — AAL, exceedance curve, return-period loss, PML, VaR, TVaR,
- **economic capital** and its annual charge,
- **risk contributions per asset**, which is the output that drives decisions,
- **reliability and market exposure** — unserved energy, revenue at risk.

## Install

`rsk` builds on `hzrd`, so install that first:

```bash
git clone https://github.com/joe-hagerty-dsml/hzrd.git
git clone https://github.com/joe-hagerty-dsml/rsk.git

python -m venv .venv && source .venv/bin/activate
pip install -e ./hzrd
pip install -e './rsk[dashboard]'
```

Verify:

```bash
cd rsk && pytest -q && rsk --help
```

## Run the chain

```bash
rsk run --state RI --days 365        # drive hzrd, then the full risk chain
rsk assets ingest --state RI         # load a real asset registry
rsk viz serve --data-dir out/RI      # interactive exposure dashboard
```

Rhode Island is the standard smoke test: small enough to finish on a laptop,
real enough to be meaningful.

## Use the kernels directly

Every stage is pure NumPy and usable on its own — the fastest way to
understand the chain is to run it end to end on synthetic numbers:

```python
import numpy as np
from rsk.fragility import kernels as frag
from rsk.loss import kernels as loss
from rsk.metrics import kernels as m
from rsk.capital import kernels as cap

rng = np.random.default_rng(0)
n_assets = 40

# hazard index -> outage probability (lognormal fragility: median, beta)
hazard_index = rng.uniform(0.0, 1.0, n_assets)
p_out = frag.outage_probability(hazard_index, median=0.55, beta=0.45)

# outage probability -> annual event frequency
freq = loss.annual_event_frequency(p_out, days_per_year=365.0, cap=52.0)

# frequency + consequence -> simulated annual loss per asset
asset_losses = loss.simulate_annual_losses(
    frequency=freq,
    capacity_mw=rng.uniform(5.0, 60.0, n_assets),
    n_sims=20_000,
    lmp_usd_mwh=np.full(n_assets, 45.0),
    restoration_median_h=6.0,       # lognormal restoration duration
    restoration_beta=0.7,
    restoration_max_h=72.0,
    repair_fixed_usd=15_000.0,      # consequence model
    repair_per_mw_usd=9_000.0,
    include_lost_revenue=True,
    include_repair_cost=True,
    rng=rng,
    severity_cov=0.3,
)

portfolio = asset_losses.sum(axis=1)
print(f"AAL              ${m.aal(portfolio):>14,.0f}")
print(f"1-in-100 loss    ${m.return_period_loss(portfolio, np.array([100.0]))[0]:>14,.0f}")
print(f"PML (1-in-250)   ${m.pml(portfolio, return_period=250.0):>14,.0f}")
print(f"VaR  99%         ${m.value_at_risk(portfolio, 0.99):>14,.0f}")
print(f"TVaR 99%         ${m.tail_value_at_risk(portfolio, 0.99):>14,.0f}")
print(f"economic capital ${cap.economic_capital(portfolio, 0.99, method='tvar'):>14,.0f}")
```

Note what the loss model asks for: capacity, price, a **restoration duration
distribution** and a repair cost structure. Severity is not a free-floating
lognormal — it is built from how long the asset is out and what it costs to
put back, which is the form a utility can actually calibrate.

**Read TVaR, not VaR.** VaR is a quantile and is blind to everything beyond
it; it is also not coherent, so a portfolio can look riskier than the sum of
its parts. TVaR averages the tail and behaves. Both are reported because
lenders and regulators ask for VaR.

## Dependence changes the answer more than anything else

```python
from rsk.dependence import kernels as dep

corr = dep.spatial_correlation(lats, lons, length_km=75.0)      # exp(-d/l) matrix
correlated = dep.t_copula_reorder(asset_losses, corr, rng, df=4.0)

m.tail_value_at_risk(asset_losses.sum(axis=1), 0.99)   # $589,734,643  independent
m.tail_value_at_risk(correlated.sum(axis=1), 0.99)     # $704,331,569  t-copula, +19%
```

Assets in one corridor fail in the same storm. Treating them as independent
understates the tail, always. Moving from a Gaussian to a $t$ copula moves the
1-in-250 loss more than refining any single fragility curve will.

## Attribute the number

```python
from rsk.allocation import kernels as alloc

contrib = alloc.euler_tvar_allocation(correlated, alpha=0.99)
contrib.sum()        # $704,331,569 - exactly the portfolio TVaR
contrib.argmax()     # the asset carrying the most tail risk
```

Euler contributions sum exactly to the portfolio measure, so "replace these
300 poles" follows from the arithmetic rather than from judgement.

## Where to go next

| If you want to… | Read |
|---|---|
| Use the full API | [User guide](user-guide.md) |
| Check the mathematics | [Mathematical reference](theory.md) |
| Understand the hazard inputs | [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) |
| Verify behaviour yourself | [User acceptance tests](uat.md) |
