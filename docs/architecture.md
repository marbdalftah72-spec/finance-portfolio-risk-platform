# Architecture

## Layers

```
CLI (cli.py) ──────────────┐
                           ▼
API facade (api.py) ── orchestrates everything, returns plain dicts/lists
                           │
   ┌───────────────┬───────┼──────────────┬───────────────┐
   ▼               ▼       ▼              ▼               ▼
Analytics      Portfolio  Scenarios    Market data    Output
risk, returns, ops,       stress,      data_loader,   reporting,
statistics,    diversif., simulation,  currency,      persistence,
benchmark,     attribution optimizer   liquidity      alerts
                   │
                   ▼
Domain core: models.py (Asset/Position/Transaction/Portfolio)
             validation.py, errors.py, config.py
```

## Principles

1. **Standard library only.** No third-party runtime dependencies; every
   formula (including the inverse normal CDF, Acklam approximation plus one
   Halley refinement) is implemented and readable in-tree.
2. **Validation at the boundary.** All external data — tickers, currency
   codes, weights, prices, shocks, CSV rows, JSON envelopes, configuration —
   is validated before it reaches analytics. Failures raise typed errors
   from `errors.py`, all deriving from `FinanceRiskError`.
3. **Pure analytics.** Functions in `statistics`, `returns`, `risk`,
   `diversification`, `benchmark` and `attribution` are pure functions of
   numeric series. They never mutate portfolios or touch the filesystem.
4. **Determinism.** Monte Carlo (`simulation`) and optimisation
   (`optimizer`) take explicit seeds. The demo data generator is seeded, so
   examples and tests are reproducible byte-for-byte.
5. **State lives in one place.** `FinanceRiskAPI` holds the current
   portfolio, price history and `PlatformConfig`; the CLI is a thin
   argument-parsing shell over it, so CLI and programmatic use can never
   diverge.

## Module map

| Module | Responsibility |
|---|---|
| `errors.py` | Typed exception hierarchy |
| `validation.py` | Reusable input validators returning cleaned values |
| `models.py` | `Asset`, `Position`, `Transaction`, `Portfolio` dataclasses |
| `config.py` | `PlatformConfig` with validation and JSON round-trip |
| `statistics.py` | Descriptive statistics, normal CDF/PPF |
| `returns.py` | Simple/log/cumulative/annualised/rolling returns |
| `risk.py` | Volatility, Sharpe/Sortino/Calmar, beta/alpha, VaR/CVaR, drawdown |
| `portfolio_ops.py` | Drift, rebalancing trades, covariance/correlation, variance |
| `diversification.py` | HHI, effective positions, entropy, score |
| `stress.py` | Built-in and custom stress scenarios, sensitivity |
| `simulation.py` | GBM and bootstrap Monte Carlo |
| `optimizer.py` | Long-only max-Sharpe / min-volatility search, frontier |
| `attribution.py` | Return and risk contributions |
| `benchmark.py` | Capture ratios, active return, appraisal ratio |
| `liquidity.py` | Days-to-liquidate, haircuts, illiquid weight |
| `currency.py` | Rate-table conversion and currency exposure |
| `alerts.py` | Threshold-based risk alerts |
| `data_loader.py` | Wide/long price CSV and returns JSON ingestion |
| `persistence.py` | Versioned, atomic JSON portfolio storage |
| `reporting.py` | Text/Markdown/JSON/CSV renderers |
| `demo.py` | Seeded synthetic demo portfolio and price history |
| `api.py` | `FinanceRiskAPI` facade |
| `cli.py` | `argparse` command-line interface |

## Data flow for an analysis

1. A portfolio is loaded (demo, JSON file, or constructed in code) and a
   price history is attached (demo, CSV, or `set_price_history`).
2. `FinanceRiskAPI.asset_returns()` aligns series to a common length and
   converts prices to simple returns.
3. Portfolio weights (invested value, renormalised over assets with data)
   combine asset returns into a portfolio return series.
4. Risk, benchmark, attribution, alert and simulation subsystems consume
   that series; stress and diversification consume the portfolio directly.
5. `reporting` renders summaries; `persistence` stores portfolios.

## Persistence format

```json
{
  "schema_version": 1,
  "kind": "portfolio",
  "data": { "name": "...", "base_currency": "USD", "cash": 0.0,
            "positions": [ ... ], "transactions": [ ... ] }
}
```

Writes are atomic (temporary file in the same directory, then rename).
Unknown schema versions are rejected rather than guessed at.

## Testing

`tests/` contains a `unittest` suite covering every subsystem, including
known-value checks (e.g. beta of the market against itself is 1, component
risk contributions sum to portfolio volatility, a hand-computed drawdown
path) and CLI end-to-end tests via `cli.main([...])`.
