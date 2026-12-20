# User Guide

## 1. Run the demo

```bash
export PYTHONPATH=src
python3 -m finance_risk_platform demo
```

You get a text report for the built-in synthetic portfolio: positions,
weights, unrealised P&L, diversification score, headline risk metrics and
any alerts.

## 2. Analyse your own portfolio

Export the demo as a template, edit it, and analyse the edited file:

```bash
python3 -m finance_risk_platform export-demo --out my_portfolio.json
# edit my_portfolio.json: name, cash, positions (asset, quantity,
# average_cost, current_price)
python3 -m finance_risk_platform --portfolio my_portfolio.json analyze
```

Each position needs an `asset` object (`ticker`, `name`, `asset_class`,
`sector`, `currency`), a `quantity` (negative for short positions), an
`average_cost` and a `current_price`.

## 3. Supply price history

Risk metrics need a price history. Two CSV layouts are accepted:

Wide — one column per ticker:

```csv
date,ACME,BNDX,BENCH
2026-01-01,170.10,100.20,4100.0
2026-01-02,171.40,100.25,4125.5
```

Long — one row per observation:

```csv
date,ticker,close
2026-01-01,ACME,170.10
2026-01-01,BNDX,100.20
```

```bash
python3 -m finance_risk_platform --portfolio my_portfolio.json \
    --prices prices.csv risk
```

Include a `BENCH` column/series to enable the `benchmark` command.
Series are aligned to their common (most recent) length.

## 4. Commands

| Command | Purpose |
|---|---|
| `demo` | Demo portfolio report |
| `analyze [--format text\|markdown\|json\|csv] [--out FILE]` | Full report |
| `risk` | Risk metrics as JSON (volatility, Sharpe, VaR, drawdown, …) |
| `alerts` | Threshold breaches (concentration, volatility, …) |
| `benchmark` | Beta, alpha, capture ratios vs `BENCH` |
| `attribution` | Per-position weight, risk share, average contribution |
| `stress [--scenario NAME]` | Six built-in scenarios, worst first |
| `optimize [--objective max_sharpe\|min_volatility] [--candidates N]` | Long-only optimised weights |
| `simulate [--years Y] [--paths N]` | Monte Carlo terminal-value summary |
| `rebalance --equal-weight` or `--target '{"ACME":0.6,"BNDX":0.4}'` | Trade plan (sells first) |
| `convert --currency EUR` | Portfolio value and exposure in another currency |
| `export-demo --out FILE` | Write the demo portfolio JSON |

Global options `--portfolio FILE` and `--prices FILE` come **before** the
subcommand.

## 5. Use it from Python

```python
from finance_risk_platform import FinanceRiskAPI, PlatformConfig

api = FinanceRiskAPI(config=PlatformConfig(risk_free_rate=0.03,
                                           var_confidence=0.99))
api.load_portfolio_file("my_portfolio.json")
api.load_prices_csv("prices.csv")

print(api.risk_metrics())
print(api.stress_scenario("market_crash_2008"))
print(api.rebalance_plan({"ACME": 0.6, "BNDX": 0.4}))
print(api.full_report("markdown"))
```

Every API method returns plain dicts/lists that serialise directly to JSON.

## 6. Configuration

`PlatformConfig` fields: `base_currency`, `risk_free_rate`,
`periods_per_year` (252 for daily data), `var_confidence`,
`rebalance_tolerance`, `monte_carlo_paths`, `monte_carlo_seed`.
It can be saved/loaded as JSON via `config.save(path)` /
`PlatformConfig.load(path)`; unknown keys are rejected.

## 7. Troubleshooting

- **`no portfolio loaded`** — call `load_demo()`, `set_portfolio()` or
  `load_portfolio_file()` first (the CLI loads the demo by default).
- **`weights must sum to 1.0`** — rebalance targets must be complete.
- **`no price history for benchmark BENCH`** — add a `BENCH` series to
  your price file, or call `benchmark_metrics("YOUR_TICKER")` from Python.
- **Invalid ticker/currency** — tickers are alphanumeric (`.`, `-` allowed,
  max 15 chars); currencies are 3-letter ISO codes.
