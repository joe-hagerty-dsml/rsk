# rsk

**Actuarial & probabilistic risk platform for energy infrastructure** — assets,
power systems, and power markets — built on top of the [`hzrd`](../hzrd) hazard
platform.

[![ci](https://github.com/joe-hagerty-dsml/rsk/actions/workflows/ci.yml/badge.svg)](https://github.com/joe-hagerty-dsml/rsk/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![code style](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

`rsk` consumes `hzrd`'s per-cell hazard gold tables and turns them into
asset-level risk: it snaps real energy assets (power plants, transmission lines,
gas/LNG, DER/BESS) onto the hazard grid, translates hazard into asset impact via
fragility/vulnerability curves, drives open-source network simulators, and values
the impact at market prices — then surfaces it all as an interactive dashboard.
On this foundation it grows a deep actuarial core (loss distributions, EP curves/
PML, economic capital, dependence/copulas, price risk, reliability cost).

## Relationship to hzrd

`rsk` **depends on** `hzrd` (unidirectional). It imports `hazard_platform` for:
the schema registry, the source cache, confidence scoring, state bounding boxes,
and the hazard producer (`run_one_state`). `hzrd` is unaware of `rsk`.

## Layout

```
src/rsk/
  assets/         # asset registry + H3 grid snapping (HIFLD/GPPD sources)
  fragility/      # vulnerability curves: hazard index → asset impact
  loss/           # compound-Poisson frequency/severity simulation
  dependence/     # spatial correlation + Gaussian / t copula reordering
  metrics/        # AAL, EP curve, return-period loss, PML, VaR, TVaR
  capital/        # economic capital and cost-of-capital charge
  allocation/     # Euler risk contributions, analytical marginal AAL
  uq/             # Monte-Carlo error, bootstrap CI, Sobol sensitivity
  calibration/    # MLE fitting and goodness-of-fit diagnostics
  reliability/    # unserved energy and its cost
  price_risk/     # LMP scenarios and revenue-at-risk
  market/         # LMP providers + economic exposure
  adapters/       # network sim adapters (mock / pandapower / gas)
  viz/            # exposure report + interactive Dash dashboard
  orchestration/  # runner: drive hzrd hazards → risk-decoration chain
```

## Dev setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ../hzrd            # editable hzrd
pip install -e '.[dashboard]'     # rsk + dashboard extra
pytest
```

## Run

```bash
rsk run --state RI --days 365                 # drive hzrd + full risk chain
rsk assets ingest --state RI                  # real asset registry
rsk viz serve --data-dir out/RI               # interactive dashboard
```

## Documentation

| Document | Covers |
|---|---|
| [Getting started](docs/getting-started.md) | Install, run the chain, read the outputs |
| [User guide](docs/user-guide.md) | Every stage of the risk chain |
| [Mathematical reference](docs/theory.md) | Actuarial and probabilistic foundations |
| [Acceptance tests](docs/uat.md) | Scenarios traced to automated tests |
| [Development lifecycle](docs/sdlc.md) | Branching, verification, release policy |
| [Contributing](CONTRIBUTING.md) | Development setup and the three gates |
| [Changelog](CHANGELOG.md) | Version history |

Runnable: [`01_risk_chain.ipynb`](examples/notebooks/01_risk_chain.ipynb)

## The suite

Four libraries that compose, plus two that feed them:

```
        filt ──────────────┬──────────────┐
   (numerics, backends)    │              │
                        nodal           firm
                   (price scenarios) (generation scenarios)
                           └──────┬───────┘
                                  ▼
                                 arb
                        (storage dispatch)

        hzrd ─────────────▶ rsk
   (hazard indices)    (asset & portfolio risk)
```

| Repository | Role |
|---|---|
| [`filt`](https://github.com/joe-hagerty-dsml/filt) | state-space filtering, scoring rules, tail estimation, array backends |
| [`nodal`](https://github.com/joe-hagerty-dsml/nodal) | multi-ISO price forecasting and benchmark harness |
| [`firm`](https://github.com/joe-hagerty-dsml/firm) | coherent probabilistic renewable generation forecasting |
| [`arb`](https://github.com/joe-hagerty-dsml/arb) | degradation-aware battery dispatch and capture-rate backtests |
| [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) | physics-first spatio-temporal hazard modelling |
| [`rsk`](https://github.com/joe-hagerty-dsml/rsk) | actuarial risk, capital and allocation for energy assets |

## License

MIT — see [LICENSE](LICENSE).
