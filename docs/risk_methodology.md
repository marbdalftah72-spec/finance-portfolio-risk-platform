# Risk Methodology

Conventions: returns are per-period (daily by default, 252 periods/year).
Annualised return is geometric; volatility scales with √time. Sample
statistics (denominator n−1) are used unless stated otherwise.

## Return measures

- Simple return: `r_t = P_t / P_{t-1} − 1`; log return: `ln(P_t / P_{t-1})`.
- Cumulative return compounds: `Π(1 + r_t) − 1`.
- Annualised (geometric): `(1 + cumulative)^(periods_per_year / n) − 1`.

## Volatility and risk-adjusted return

- Volatility `σ_ann = stdev(r) × √252`.
- Downside deviation uses only shortfalls below the target (default 0,
  or the per-period risk-free rate inside Sortino).
- Sharpe = `(annualised return − risk-free rate) / σ_ann`.
- Sortino replaces σ with downside deviation, so upside volatility is not
  penalised.
- Calmar = annualised return / maximum drawdown depth.

## Market-relative measures

- Beta `β = cov(r_asset, r_market) / var(r_market)`.
- Jensen's alpha (annualised):
  `r_asset − [r_f + β (r_market − r_f)]` using geometric annualised returns.
- Tracking error = annualised stdev of active returns `r − r_benchmark`;
  information ratio = active annualised return / tracking error.
- Up/down capture compound portfolio and benchmark returns over periods
  where the benchmark rose/fell, then take the ratio. A value of 1.0 means
  the portfolio matched the benchmark in those periods; for down capture,
  below 1.0 is defensive.
- Appraisal ratio = alpha / annualised residual (unsystematic) volatility.

## Value-at-Risk and expected shortfall

All VaR figures are reported as **positive losses**.

- **Historical VaR** at confidence c: the negative of the (1−c) percentile
  of observed returns (linear interpolation), floored at zero.
- **Parametric (Gaussian) VaR**: `−(μ − z_c · σ)` per period, where `z_c`
  is the inverse normal CDF. Assumes normally distributed returns; it will
  understate tail risk for fat-tailed series.
- **CVaR / expected shortfall**: mean loss among observations at or below
  the VaR quantile. CVaR ≥ VaR and reacts to tail severity, not just the
  threshold.

VaR is a quantile, not a maximum loss: at 95% confidence, losses worse
than VaR are expected on about 5% of periods.

## Drawdown

The wealth index `W_t = Π(1 + r)` is tracked against its running peak.
Maximum drawdown is the largest peak-to-trough decline, reported with the
peak, trough and (if it occurred) recovery indices. The ulcer index is the
root-mean-square drawdown, penalising both depth and duration.

## Diversification

- Herfindahl index `HHI = Σ w_i²` (1/n for equal weights, 1 for a single
  position); effective number of positions `= 1 / HHI`.
- Normalised entropy scales Shannon entropy of the weights to [0, 1].
- The 0–100 score blends effective-positions ratio (60%) and normalised
  entropy (40%). It is a concentration heuristic, not a risk measure:
  it ignores correlations. Pair it with volatility and average pairwise
  correlation (`portfolio_ops.average_pairwise_correlation`).

## Stress testing

Scenarios apply instantaneous fractional shocks by asset class (or by
ticker for custom scenarios) to current market values; cash is shocked
only if a `cash` shock is specified. There is no rebalancing, liquidity
feedback or path dependency — results are first-order P&L estimates.
Built-in shocks are illustrative, not calibrated forecasts.

## Monte Carlo

- **GBM**: `dS/S = μ dt + σ dW`, discretised exactly in log space.
  Drift/volatility can be estimated from history
  (`estimate_gbm_parameters`); historical drift is notoriously noisy, so
  treat mean terminal values with scepticism and focus on quantiles.
- **Bootstrap**: resamples observed per-period returns with replacement,
  preserving the empirical distribution (including fat tails) but assuming
  independence across periods.
- Both are seeded for reproducibility. `probability_of_loss` and
  simulation VaR come from the terminal-value distribution.

## Optimisation

Long-only weights are searched by sampling the simplex with a seeded
Dirichlet(1,…,1) distribution (plus the equal-weight portfolio) and
keeping the best candidate for max-Sharpe or min-volatility, using the
annualised sample covariance matrix. This is a transparent approximation:
with a few thousand candidates it reliably beats equal weighting on the
chosen objective in-sample, but it is not an exact QP solution and
in-sample optima overfit estimated means/covariances. An optional
`max_weight` cap rejects over-concentrated candidates.

## Attribution

Component risk contributions use Euler's theorem for homogeneous risk:
`CRC_i = w_i (Σw)_i / σ_p`, and `Σ CRC_i = σ_p` exactly. Percentage risk
contributions therefore show which positions actually drive portfolio
volatility, which often differs sharply from capital weights.

## Limitations

- No corporate actions, dividends, fees (except transaction fees),
  taxes, slippage or market-impact modelling beyond liquidity haircuts.
- Currency rates are caller-supplied constants; FX volatility is not
  modelled.
- Historical estimates assume the past distribution is representative.
- Nothing here is investment advice.
