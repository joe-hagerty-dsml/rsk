# Changelog

All notable changes to `rsk` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1]

### Added
- `rsk.viz.plat_maps` - `contribution_map` and `hazard_exposure_map`, drawn
  on the GPU through `plat`. The contribution map renders an Euler-TVaR
  allocation, which sums exactly to the portfolio measure, so it is an exact
  decomposition of tail risk rather than an indicative one. The exposure map
  draws `hzrd` hazard cells underneath the assets exposed to them, which is
  the only practical way to tell a mis-snapped asset from a genuinely
  fragile one.
- `__version__` on the package, which it did not carry.
- Explicit declaration of every directly imported runtime dependency.
- Continuous integration with a lint configuration matched to the codebase.

### Fixed
- The convergence pitfall in the user guide named `n_years`, a parameter that
  exists nowhere in the library. The simulation count is `LossConfig.n_sims`.

## [0.1.0]

### Added
- Asset, market and network risk chains built on the hazard platform.
- Multi-peril loss aggregation with per-hazard severity.
- Calibration module with observation ingest and kernel fitting.

