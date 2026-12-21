# Finance Portfolio Risk Platform

A dependency-free **portfolio analytics and risk management platform**
written in pure Python (standard library only, Python 3.10+). It models
portfolios, positions and transactions; computes return and risk statistics;
runs stress tests and Monte Carlo simulations; optimises long-only weights;
attributes return and risk; compares against a benchmark; and produces
text / Markdown / JSON / CSV reports through both an API-like facade and a
command-line interface.

> Synthetic demo data is generated locally with a fixed seed. This project
> is an analytics toolkit, not investment advice, and it never connects to
> a broker or a market-data feed.

## Features

| Subsystem | What it does |
|---|---|
| Domain models | `Asset`, `Position`, `Transaction`, `Portfolio` with validation, average-cost accounting, mark-to-market, allocation breakdowns |
| Statistics | Mean, variance, covariance, correlation, percentiles, skewness, kurtosis, normal CDF/PPF |
| Returns | Simple/log returns, cumulative and annualised return, wealth index, rolling returns, portfolio return series |
| Risk | Volatility, downside deviation, Sharpe, Sortino, Calmar, beta, Jensen's alpha, tracking error, information ratio, historical/parametric VaR, CVaR (expected shortfall), max drawdown with peak/trough/recovery, ulcer index, tail ratio |
| Portfolio ops | Weight drift, rebalancing trade plans (sells first), covariance/correlation matrices, portfolio variance, equal and inverse-volatility weights |
| Diversification | Herfindahl index, effective number of positions, concentration ratios, entropy, 0–100 diversification score |
| Stress testing | Six built-in asset-class scenarios (2008 crash, rate shock, inflation spike, tech selloff, mild correction, bull rally), custom ticker shocks, sensitivity tables |
| Simulation | Seeded Monte Carlo: geometric Brownian motion and historical bootstrap, loss probability, simulation VaR |
| Optimisation | Long-only max-Sharpe and min-volatility portfolios via reproducible Dirichlet search, optional max-weight cap, approximate efficient frontier |
| Attribution | Contribution to return, marginal/component/percentage risk contributions (components sum exactly to portfolio volatility) |
| Benchmark | Up/down capture, batting average, active return, appraisal ratio, full benchmark report |
| Liquidity | Days-to-liquidate at a participation rate, liquidation haircuts, illiquid weight |
| Currency | Explicit rate table conversion, per-position currency exposure |
| Alerts | Rule-based concentration, sector, volatility, drawdown, VaR and cash alerts |
| Data ingestion | Wide (`date,AAA,BBB`) and long (`date,ticker,close`) price CSVs, returns JSON, series alignment |
| Persistence | Versioned JSON portfolio files, atomic writes, typed errors |
| Reporting | Text, Markdown, JSON and CSV reports |
| Interfaces | `FinanceRiskAPI` facade (dicts in/out, JSON-ready) and a full CLI |

## Quick start

No installation or dependencies are required:

```bash
cd project11-finance-portfolio-risk-platform
export PYTHONPATH=src

python3 -m finance_risk_platform demo
python3 -m finance_risk_platform analyze --format markdown
python3 -m finance_risk_platform risk
python3 -m finance_risk_platform stress
python3 -m finance_risk_platform stress --scenario market_crash_2008
python3 -m finance_risk_platform optimize --objective min_volatility
python3 -m finance_risk_platform simulate --years 3 --paths 5000
python3 -m finance_risk_platform rebalance --equal-weight
python3 -m finance_risk_platform alerts
python3 -m finance_risk_platform benchmark
python3 -m finance_risk_platform attribution
python3 -m finance_risk_platform convert --currency EUR
python3 -m finance_risk_platform export-demo --out demo_portfolio.json
python3 -m finance_risk_platform --portfolio demo_portfolio.json analyze
python3 -m finance_risk_platform --prices examples/prices.csv analyze
```

Optionally install it as a package (still zero runtime dependencies):

```bash
pip install .
finance-risk demo
```

## Python API

```python
from finance_risk_platform import FinanceRiskAPI

api = FinanceRiskAPI()
api.load_demo()                       # synthetic portfolio + price history

print(api.summary()["total_value"])
print(api.risk_metrics())             # volatility, Sharpe, VaR, drawdown, ...
print(api.benchmark_metrics())        # beta, alpha, capture ratios, ...
print(api.stress_tests())             # all six scenarios, worst first
print(api.optimize("max_sharpe"))     # long-only optimised weights
print(api.monte_carlo(horizon_years=1.0))  # terminal-value distribution summary
print(api.alerts())
print(api.full_report("markdown"))
```

Build your own portfolio:

```python
from finance_risk_platform import Asset, Portfolio, Position

portfolio = Portfolio("My Portfolio", cash=5_000, positions=[
    Position(Asset("ACME", "Acme Technologies", "equity", "Technology"),
             quantity=100, average_cost=150.0, current_price=182.50),
    Position(Asset("BNDX", "Aggregate Bond Fund", "bond", "Fixed Income"),
             quantity=200, average_cost=98.0, current_price=101.30),
])
print(portfolio.total_value, portfolio.weights())
```

Lower-level modules are independently usable, e.g.
`finance_risk_platform.risk.historical_var(returns, 0.99)`.

## Project layout

```
project11-finance-portfolio-risk-platform/
├── README.md
├── LICENSE                  # MIT
├── pyproject.toml
├── Makefile
├── docs/
│   ├── architecture.md
│   ├── user_guide.md
│   ├── api_reference.md
│   └── risk_methodology.md
├── examples/
│   ├── demo_portfolio.json  # generated demo portfolio (schema v1)
│   └── prices.csv           # synthetic wide-format price history
├── src/finance_risk_platform/
│   ├── __init__.py  __main__.py  cli.py  api.py  config.py  errors.py
│   ├── models.py  validation.py  statistics.py  returns.py  risk.py
│   ├── portfolio_ops.py  diversification.py  stress.py  simulation.py
│   ├── optimizer.py  attribution.py  benchmark.py  liquidity.py
│   ├── currency.py  alerts.py  data_loader.py  persistence.py
│   ├── reporting.py  demo.py
└── tests/                   # unittest suite (142 tests)
```

## Running the tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
# or
make test
```

## Design notes

- **Standard library only.** Every formula is implemented explicitly
  (including the inverse normal CDF) so the maths is auditable.
- **Validation first.** Tickers, currencies, weights, prices, shocks and
  configuration are validated at the boundary with typed errors
  (`ValidationError`, `InsufficientDataError`, `PersistenceError`,
  `ConfigurationError`).
- **Deterministic.** Simulations and optimisation are seeded; the same
  inputs always produce the same outputs.
- **Honest approximations.** The optimiser is a seeded random search over
  the weight simplex, not a QP solver; Monte Carlo uses GBM/bootstrap
  assumptions documented in `docs/risk_methodology.md`.

## License

MIT — see [LICENSE](LICENSE).


---

## 🖼️ Project Snapshot

![Portfolio Risk Platform cover](https://capsule-render.vercel.app/api?type=waving&color=0:1e3c72,100:2a5298&height=160&section=header&text=Portfolio%20Risk%20Platform&fontSize=38&fontColor=ffffff&animation=fadeIn)

![Portfolio Risk Platform repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=finance-portfolio-risk-platform&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)
