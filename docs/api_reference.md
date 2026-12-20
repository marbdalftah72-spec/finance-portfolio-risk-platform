# API Reference

All public functions validate their inputs and raise subclasses of
`FinanceRiskError` (`ValidationError`, `InsufficientDataError`,
`PersistenceError`, `ConfigurationError`).

## Facade: `FinanceRiskAPI`

| Method | Returns |
|---|---|
| `load_demo()` | summary dict; loads synthetic portfolio + prices |
| `set_portfolio(portfolio)` / `load_portfolio_file(path)` | summary dict |
| `save_portfolio_file(path)` | `{"saved": path}` |
| `load_prices_csv(path)` | tickers and observation counts |
| `set_price_history(mapping)` | — |
| `summary()` | totals, positions, allocations, diversification |
| `risk_metrics()` | annualised return/volatility, Sharpe, Sortino, drawdown, VaR/CVaR, … |
| `benchmark_metrics(ticker="BENCH")` | beta, alpha, active return, tracking error, capture ratios |
| `diversification_metrics()` | HHI, effective positions, entropy, score |
| `attribution_metrics()` | per-ticker weight / risk share / average contribution |
| `alerts()` | list of `{level, code, message}` |
| `stress_tests()` / `stress_scenario(name)` / `sensitivity()` | scenario P&L dicts |
| `rebalance_plan(target_weights)` / `equal_weight_plan()` | trade dicts, sells first |
| `optimize(objective, candidates)` | weights, expected return, volatility, Sharpe |
| `monte_carlo(horizon_years, paths)` | terminal-value distribution summary |
| `liquidity(average_daily_volumes)` | profiles + illiquid weight |
| `value_in_currency(code)` | converted total + currency exposure |
| `full_report(fmt)` | `text` \| `markdown` \| `json` \| `csv` string |

## Models (`models.py`)

- `Asset(ticker, name, asset_class="equity", sector="unknown", currency="USD")`
  — asset classes: equity, bond, cash, commodity, real_estate, crypto, fund, other.
- `Position(asset, quantity, average_cost, current_price)` — properties
  `market_value`, `cost_basis`, `unrealized_pnl`, `unrealized_pnl_pct`,
  `is_long`, `is_short`; `with_price(price)`.
- `Transaction(ticker, side, quantity, price, on, fees)` — `gross_value`,
  `net_cash_flow` (buys negative).
- `Portfolio(name, base_currency, cash, positions, transactions)` —
  `total_value`, `invested_value`, `weights()`, `allocation_by(...)`,
  `add_position`, `remove_position`, `apply_transaction(txn, asset=None)`
  (average-cost accounting; selling to zero removes the position),
  `mark_to_market(prices)`, `to_dict()` / `from_dict()`.

## Analytics modules

### `statistics`
`mean`, `variance(sample=True)`, `stdev`, `covariance`, `correlation`,
`percentile(q)`, `median`, `skewness`, `excess_kurtosis`, `zscore`,
`normal_cdf`, `normal_ppf`, `summary`.

### `returns`
`simple_returns`, `log_returns`, `cumulative_return`, `wealth_index`,
`annualized_return`, `arithmetic_annualized_return`, `excess_returns`,
`rolling_returns(window)`, `portfolio_returns(weights, asset_returns)`,
`convert_log_to_simple`, `convert_simple_to_log`. `TRADING_DAYS = 252`.

### `risk`
`volatility`, `downside_deviation`, `sharpe_ratio`, `sortino_ratio`,
`calmar_ratio`, `beta`, `alpha`, `tracking_error`, `information_ratio`,
`historical_var(confidence, portfolio_value)`, `parametric_var`,
`conditional_var` (expected shortfall), `max_drawdown` → `Drawdown(depth,
peak_index, trough_index, recovery_index)`, `drawdown_series`,
`ulcer_index`, `tail_ratio`, `risk_report`.

VaR/CVaR are returned as **positive loss** fractions (or currency amounts
when `portfolio_value` is given).

### `portfolio_ops`
`weight_drift`, `max_drift`, `needs_rebalance(tolerance)`,
`rebalance_trades(portfolio, targets, min_trade_value)` → `Trade` list,
`covariance_matrix`, `correlation_matrix`, `portfolio_variance`,
`portfolio_volatility`, `expected_portfolio_return`, `equal_weights`,
`inverse_volatility_weights`, `average_pairwise_correlation`.

### `diversification`
`herfindahl_index`, `effective_number_of_positions`,
`concentration_ratio(top_n)`, `largest_position`, `entropy`,
`normalized_entropy`, `diversification_score` (0–100),
`group_concentration`, `diversification_report`.

### `stress`
`BUILTIN_SCENARIOS` (market_crash_2008, rate_shock, inflation_spike,
tech_selloff, mild_correction, bull_rally),
`apply_asset_class_scenario`, `apply_ticker_scenario`, `uniform_shock`,
`run_all_scenarios` (worst first), `worst_case`, `sensitivity_table`.
Shocks are fractional moves and must be greater than −100%.

### `simulation`
`monte_carlo_gbm(initial_value, annual_drift, annual_volatility,
horizon_years, paths, steps_per_year, seed)`,
`bootstrap_simulation(returns, initial_value, horizon_periods, paths, seed)`,
`estimate_gbm_parameters(returns)`; `SimulationResult` exposes
`mean_terminal`, `median_terminal`, `percentile_terminal(q)`,
`probability_of_loss`, `value_at_risk(confidence)`, `summary()`.

### `optimizer`
`max_sharpe_portfolio(asset_returns, risk_free_rate, candidates, seed,
max_weight)`, `min_volatility_portfolio(...)`,
`efficient_frontier(asset_returns, points, candidates, seed)`.
Long-only; seeded Dirichlet search including the equal-weight candidate.

### `attribution`
`contribution_to_return`, `average_contribution`,
`marginal_risk_contributions`, `component_risk_contributions`
(sum = portfolio volatility), `percentage_risk_contributions`,
`attribution_report`.

### `benchmark`
`active_return`, `up_capture`, `down_capture`, `batting_average`,
`appraisal_ratio`, `benchmark_report`.

### `liquidity`, `currency`, `alerts`
`days_to_liquidate`, `liquidity_profiles`, `liquidation_value(haircut)`,
`illiquid_weight`; `CurrencyConverter(rates_per_usd)` with `convert`,
`portfolio_value_in`, `currency_exposure`;
`evaluate_alerts(portfolio, returns, AlertThresholds(...))`.

### `data_loader`, `persistence`, `reporting`, `config`
`parse_wide_price_csv`, `parse_long_price_csv`, `load_price_csv`
(auto-detects layout), `load_returns_json`, `align_series`,
`prices_to_returns`; `save_portfolio` / `load_portfolio` (schema v1,
atomic), `save_json`; `portfolio_summary`, `render_text_report`,
`render_markdown_report`, `render_json_report`, `positions_csv`,
`format_pct`, `format_money`; `PlatformConfig` with `save`/`load`.
