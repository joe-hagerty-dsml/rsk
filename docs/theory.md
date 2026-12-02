# Mathematical reference

The actuarial and probabilistic machinery in `rsk`, as implemented.

`rsk` consumes hazard indices from
[`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) and turns them into
asset-level risk, portfolio loss distributions, capital requirements and risk
contributions. The chain is the standard catastrophe-modeling one, applied to
energy infrastructure rather than property.

$$
\underbrace{\text{hazard}}_{\texttt{hzrd}}
\;\longrightarrow\;
\underbrace{\text{exposure}}_{\text{assets}}
\;\longrightarrow\;
\underbrace{\text{vulnerability}}_{\text{fragility}}
\;\longrightarrow\;
\underbrace{\text{financial}}_{\text{loss, capital}}
$$

---

## 1. Exposure

Assets — poles, conductors, transformers, substations, generators — are
snapped to the hazard grid, inheriting each cell's time series. Snapping
carries a **confidence**, because asset coordinates are rarely exact and a
misplaced asset inherits the wrong weather. Confidence propagates rather than
being discarded: a low-confidence placement should widen the posterior, not
silently assert a precise answer.

---

## 2. Fragility

A fragility function maps hazard intensity $h$ to the conditional probability
of failure for an asset class:

$$
p(h) = \Pr(\text{failure} \mid H = h)
$$

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fragility-dark.svg">
  <img alt="Two panels of lognormal fragility curves. On the left, three curves with medians at 0.35, 0.55 and 0.75 shift along the hazard axis. On the right, three curves with beta 0.25, 0.45 and 0.80 differ in steepness around a common median." src="figures/fragility-light.svg">
</picture>

The two parameters do different jobs: the median locates the curve along the
hazard axis, beta controls how abruptly failure probability turns on. Published
fragility curves are usually quoted in exactly these terms, which makes them
directly reusable here.

Three response forms are implemented:

| Kernel | Form | Use |
|---|---|---|
| `outage_probability` | monotone response in intensity | discrete failure |
| `piecewise_response` | linear segments between breakpoints | engineering judgment, codes |
| `derate_fraction` | continuous capacity reduction in $[0,1]$ | thermal, flow-limited plant |
| `flow_reduction` | network throughput impact | transfer-limited corridors |

Piecewise forms are deliberately first-class. Engineering standards and
inspection practice state thresholds, not smooth curves, and forcing a
lognormal CDF through three code breakpoints adds false precision.

---

## 3. Frequency and severity

Annual loss for an exposure is a **compound Poisson** sum:

$$
L = \sum_{i=1}^{N} X_i, \qquad N \sim \text{Poisson}(\lambda), \qquad X_i \sim F_X
$$

with $N \perp X_i$ and severities i.i.d. The collective risk model (Klugman,
Panjer & Willmot) separates *how often* from *how bad*, which matters because
the two are driven by different physics and calibrated from different data.

Mean and variance follow from the compound structure:

$$
\mathbb{E}[L] = \lambda\,\mathbb{E}[X], \qquad
\operatorname{Var}(L) = \lambda\,\mathbb{E}[X^2]
$$

Severity defaults to lognormal — positive, right-skewed, and closed under the
multiplicative effects that dominate repair cost.

### 3.1 Hazard-conditional frequency

Rather than a constant $\lambda$, `annual_event_frequency` derives the rate
from the hazard series through fragility, so a severe year produces a higher
event rate. This is what makes the model respond to climate rather than to a
long-run average.

---

## 4. Dependence

Assets do not fail independently: one storm hits a whole corridor. Treating
assets as independent is the single largest error available in portfolio risk,
and it always errs the same way — it understates the tail.

### 4.1 Spatial correlation

$$
\rho(d) = \exp\!\left(-\frac{d}{\ell}\right)
$$

with $d$ the great-circle distance (`haversine_km`) and $\ell$ a correlation
length. `flat_correlation` provides a constant-$\rho$ alternative for sanity
checks.

### 4.2 Copula reordering

Marginals are preserved and only the dependence structure is imposed, by
rank-reordering simulated marginals to match a target copula
(Iman–Conover in spirit):

- **`gaussian_copula_reorder`** — correlation without tail dependence. Extremes
  become asymptotically independent, which is usually optimistic.
- **`t_copula_reorder`** — adds tail dependence through the degrees-of-freedom
  parameter $\nu$. As $\nu \to \infty$ it recovers the Gaussian case; small
  $\nu$ makes joint extremes materially more likely.

The choice between them moves the 1-in-250 loss far more than refining any
marginal does. It is a modeling decision that should be stated, not buried.

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/exceedance-curve-dark.svg">
  <img alt="Exceedance probability curves on a log scale for independent, Gaussian-copula and t-copula portfolios. All three begin together at low losses and separate in the tail, with the t copula furthest right." src="figures/exceedance-curve-light.svg">
</picture>

The marginals are identical in all three curves and the average annual loss is
the same to within a fraction of a percent. Only the tail moves — which is the
entire reason dependence is modeled at all, and the reason a result quoted
without naming its copula is incomplete.

## 5. Risk metrics

Over the simulated annual-loss sample $\{L^{(k)}\}_{k=1}^{K}$:

| Metric | Definition | Reading |
|---|---|---|
| **AAL** | $\mathbb{E}[L]$ | the budget number; expected annual cost |
| **EP curve** | $\Pr(L > \ell)$ against $\ell$ | the whole picture |
| **Return period loss** | $\ell$ with $\Pr(L>\ell) = 1/T$ | the 1-in-$T$ year loss |
| **PML** | probable maximum loss at a stated return period | planning and reinsurance |
| **VaR$_\alpha$** | $\inf\{\ell : \Pr(L \le \ell) \ge \alpha\}$ | a quantile |
| **TVaR$_\alpha$** | $\mathbb{E}[L \mid L > \mathrm{VaR}_\alpha]$ | the average of the bad tail |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/convergence-dark.svg">
  <img alt="Two panels showing the average annual loss and the 99 percent TVaR against the number of simulated years, each with a 95 percent bootstrap interval. The AAL interval narrows quickly; the TVaR interval remains substantially wider at every sample size." src="figures/convergence-light.svg">
</picture>

Both estimates converge, but not at the same rate. The average annual loss is
stable by a few thousand years; the 99% TVaR still carries a visibly wide
interval at fifty thousand, because it rests on the worst 1% of them. Quoting a
tail metric without its interval overstates what the simulation knows.

### 5.1 Why TVaR rather than VaR

VaR is **not a coherent risk measure**: it can violate subadditivity, so a
portfolio can appear riskier than the sum of its parts, and it is blind to the
shape of the tail beyond the quantile. TVaR (expected shortfall) is coherent
and sees the whole tail. `rsk` reports both, because regulators and lenders
ask for VaR, but allocation and capital work from TVaR.

---

## 6. Capital

$$
EC_\alpha = \mathrm{TVaR}_\alpha(L) - \mathbb{E}[L]
$$

Economic capital is the buffer above the expected cost needed to survive a
tail year at confidence $\alpha$. `capital_charge` applies a cost-of-capital
rate to convert that buffer into an annual charge, which is what makes capital
comparable with O&M in an investment case.

---

## 7. Risk allocation

A portfolio tail number is not actionable until it is attributed to assets.
**Euler (gradient) allocation** gives each exposure its marginal contribution:

$$
\mathrm{TVaR}_\alpha(L) = \sum_i \mathrm{AC}_i,
\qquad
\mathrm{AC}_i = \mathbb{E}\!\left[L_i \mid L > \mathrm{VaR}_\alpha(L)\right]
$$

The **full allocation** property — contributions summing exactly to the
portfolio measure — is why Euler is the standard choice; it is also the
allocation consistent with RORAC optimization (Tasche). `euler_var_allocation`
provides the VaR analogue, and `analytical_marginal_aal` gives the closed-form
marginal for expected loss, which needs no simulation at all.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/allocation-dark.svg">
  <img alt="Horizontal bars of the twelve largest contributions to 99 percent TVaR, each annotated with the asset's capacity and hazard index. A minority of assets accounts for most of the tail." src="figures/allocation-light.svg">
</picture>

Euler contributions for the same portfolio, sorted. A minority of assets carries
most of the tail, and the annotations show why: contribution tracks the
combination of capacity and hazard exposure, not either alone.

**This is the number that drives decisions.** "Replace these 300 poles"
follows from contributions, not from a portfolio total.

---

## 8. Uncertainty quantification

Simulation output is itself an estimate, and reporting it without an error
bound is overconfident.

$$
\mathrm{SE} = \frac{\hat\sigma}{\sqrt{K}}
$$

`mc_standard_error` gives the convergence check; `bootstrap_ci` gives interval
estimates for tail metrics, where the normal approximation is poor precisely
because the estimator depends on few observations.

**Sobol indices** decompose output variance over input factors:

$$
S_i = \frac{\operatorname{Var}_{X_i}\!\big(\mathbb{E}[Y \mid X_i]\big)}{\operatorname{Var}(Y)},
\qquad
S_{T_i} = 1 - \frac{\operatorname{Var}_{X_{\sim i}}\!\big(\mathbb{E}[Y \mid X_{\sim i}]\big)}{\operatorname{Var}(Y)}
$$

First-order $S_i$ is the factor's own effect; total $S_{T_i}$ includes its
interactions. A large gap between them means the factor matters through
interaction, which one-at-a-time sensitivity analysis cannot see. In practice
this is how you learn that the correlation length matters more than any
fragility curve.

---

## 9. Calibration

| Kernel | Estimator |
|---|---|
| `fit_poisson_rate` | MLE: $\hat\lambda = \bar{n}$ |
| `fit_lognormal` | MLE on $\log X$: $\hat\mu, \hat\sigma$ |
| `poisson_dispersion` | $\operatorname{Var}(N)/\mathbb{E}[N]$; $\gg 1$ rejects Poisson |
| `coefficient_of_variation` | severity dispersion check |
| `relative_error` | goodness of fit against observations |

The dispersion test earns its place: overdispersed counts mean the Poisson
assumption is wrong, usually because events cluster within storms. The honest
responses are a negative binomial frequency or an explicit clustering model —
not a Poisson fit with a wider severity distribution to compensate.

---

## 10. Reliability and market exposure

Physical risk converts to customer and market consequence:

- **`unserved_energy_mwh`** — energy not delivered during an outage, the
  quantity behind SAIDI/SAIFI-style reporting.
- **`reliability_cost`** — unserved energy valued at the cost of lost load,
  which is how reliability enters an economic comparison at all.
- **`energy_at_risk_mwh`**, **`dollar_risk`** — exposure in physical and
  financial units.
- **`simulate_lmp`**, **`revenue_at_risk`** — price scenarios and the
  revenue distribution for generation and storage, so an asset's exposure to
  *price* sits in the same framework as its exposure to *weather*.

---

## Bibliography

1. Klugman, S. A., Panjer, H. H., & Willmot, G. E. (2019). *Loss Models: From Data to Decisions* (5th ed.). Wiley.
2. Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). Coherent Measures of Risk. *Mathematical Finance*, 9(3), 203–228.
3. McNeil, A. J., Frey, R., & Embrechts, P. (2015). *Quantitative Risk Management* (2nd ed.). Princeton University Press.
4. Tasche, D. (2007). Capital Allocation to Business Units and Sub-Portfolios: the Euler Principle. *arXiv:0708.2542*.
5. Iman, R. L., & Conover, W. J. (1982). A distribution-free approach to inducing rank correlation among input variables. *Communications in Statistics*, 11(3), 311–334.
6. Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical models. *Mathematics and Computers in Simulation*, 55(1–3), 271–280.
7. Saltelli, A., et al. (2010). Variance based sensitivity analysis of model output. *Computer Physics Communications*, 181(2), 259–270.
8. Mitchell-Wallace, K., Jones, M., Hillier, J., & Foote, M. (2017). *Natural Catastrophe Risk Management and Modelling*. Wiley.
9. Embrechts, P., McNeil, A. J., & Straumann, D. (2002). Correlation and dependence in risk management. In *Risk Management: Value at Risk and Beyond*. Cambridge University Press.
10. IEEE Std 1366-2022. *Guide for Electric Power Distribution Reliability Indices*.
