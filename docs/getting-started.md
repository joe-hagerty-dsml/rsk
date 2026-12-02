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
from rsk.loss import kernels as loss
from rsk.metrics import kernels as metrics
from rsk.capital import kernels as capital

rng = np.random.default_rng(0)

# 10,000 simulated years of portfolio loss
annual = loss.simulate_annual_losses(
    frequency=2.5,                 # events per year
    severity_mu=13.0,              # lognormal parameters, log-dollars
    severity_sigma=1.1,
    n_years=10_000,
    rng=rng,
)

print(f"AAL              ${metrics.aal(annual):>14,.0f}")
print(f"1-in-100 loss    ${metrics.return_period_loss(annual, 100):>14,.0f}")
print(f"VaR  99%         ${metrics.value_at_risk(annual, 0.99):>14,.0f}")
print(f"TVaR 99%         ${metrics.tail_value_at_risk(annual, 0.99):>14,.0f}")
print(f"economic capital ${capital.economic_capital(annual, 0.99):>14,.0f}")
```

**Read TVaR, not VaR.** VaR is a quantile and is blind to everything beyond
it; it is also not coherent, so a portfolio can look riskier than the sum of
its parts. TVaR averages the tail and behaves. Both are reported because
lenders and regulators ask for VaR.

## Dependence changes the answer more than anything else

```python
from rsk.dependence import kernels as dep

rho = dep.spatial_correlation(distances_km, length_scale_km=75.0)
correlated = dep.t_copula_reorder(independent_losses, rho, df=4)
```

Assets in one corridor fail in the same storm. Treating them as independent
understates the tail, always. Moving from a Gaussian to a $t$ copula moves the
1-in-250 loss more than refining any single fragility curve will.

## Attribute the number

```python
from rsk.allocation import kernels as alloc
contributions = alloc.euler_tvar_allocation(asset_losses, portfolio_losses, alpha=0.99)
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
