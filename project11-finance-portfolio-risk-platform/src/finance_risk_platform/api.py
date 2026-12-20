"""API-like facade: one object orchestrating every subsystem.

This mirrors how a REST service layer would expose the platform, without
any network dependency. Every method returns plain dicts/lists suitable
for JSON serialisation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from . import alerts as alerts_mod
from . import attribution, benchmark, diversification, optimizer
from . import portfolio_ops, reporting, risk, simulation, stress
from .config import PlatformConfig
from .currency import CurrencyConverter
from .data_loader import align_series, load_price_csv, prices_to_returns
from .demo import demo_portfolio, demo_price_history
from .errors import ValidationError
from .liquidity import illiquid_weight, liquidity_profiles
from .models import Portfolio
from .persistence import load_portfolio, save_portfolio
from .returns import portfolio_returns


class FinanceRiskAPI:
    """Stateful facade holding a portfolio, price history and config."""

    def __init__(self, portfolio: Portfolio | None = None,
                 config: PlatformConfig | None = None):
        self.config = config or PlatformConfig()
        self.portfolio = portfolio
        self.price_history: dict[str, list[float]] = {}
        self.converter = CurrencyConverter()

    # -- state management ------------------------------------------------
    def set_portfolio(self, portfolio: Portfolio) -> dict[str, Any]:
        self.portfolio = portfolio
        return self.summary()

    def load_demo(self) -> dict[str, Any]:
        self.portfolio = demo_portfolio()
        self.price_history = demo_price_history()
        return self.summary()

    def load_portfolio_file(self, path: str | Path) -> dict[str, Any]:
        self.portfolio = load_portfolio(path)
        return self.summary()

    def save_portfolio_file(self, path: str | Path) -> dict[str, Any]:
        saved = save_portfolio(self._require_portfolio(), path)
        return {"saved": str(saved)}

    def load_prices_csv(self, path: str | Path) -> dict[str, Any]:
        self.price_history = load_price_csv(path)
        return {"tickers": sorted(self.price_history),
                "observations": {t: len(v) for t, v in self.price_history.items()}}

    def set_price_history(self, history: Mapping[str, Sequence[float]]) -> None:
        self.price_history = {t: [float(p) for p in v]
                              for t, v in history.items()}

    def _require_portfolio(self) -> Portfolio:
        if self.portfolio is None:
            raise ValidationError("no portfolio loaded; call load_demo() or "
                                  "set_portfolio() first")
        return self.portfolio

    # -- analysis ---------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return reporting.portfolio_summary(self._require_portfolio())

    def asset_returns(self) -> dict[str, list[float]]:
        if not self.price_history:
            raise ValidationError("no price history loaded")
        aligned = align_series(self.price_history)
        return prices_to_returns(aligned)

    def portfolio_return_series(self) -> list[float]:
        portfolio = self._require_portfolio()
        returns = self.asset_returns()
        weights = {p.ticker: p.market_value / portfolio.invested_value
                   for p in portfolio.positions
                   if p.ticker in returns}
        if not weights:
            raise ValidationError("no price history for any held position")
        total = sum(weights.values())
        weights = {t: w / total for t, w in weights.items()}
        return portfolio_returns(weights, {t: returns[t] for t in weights})

    def risk_metrics(self) -> dict[str, float]:
        return risk.risk_report(self.portfolio_return_series(),
                                self.config.risk_free_rate,
                                self.config.periods_per_year)

    def benchmark_metrics(self, benchmark_ticker: str = "BENCH") -> dict[str, float]:
        returns = self.asset_returns()
        if benchmark_ticker not in returns:
            raise ValidationError(f"no price history for benchmark {benchmark_ticker}")
        return benchmark.benchmark_report(
            self.portfolio_return_series(), returns[benchmark_ticker],
            self.config.risk_free_rate, self.config.periods_per_year)

    def diversification_metrics(self) -> dict[str, Any]:
        portfolio = self._require_portfolio()
        weights = {p.ticker: p.market_value / portfolio.invested_value
                   for p in portfolio.positions}
        return diversification.diversification_report(weights)

    def attribution_metrics(self) -> list[dict]:
        portfolio = self._require_portfolio()
        returns = self.asset_returns()
        weights = {p.ticker: p.market_value / portfolio.invested_value
                   for p in portfolio.positions if p.ticker in returns}
        total = sum(weights.values())
        weights = {t: w / total for t, w in weights.items()}
        return attribution.attribution_report(
            weights, {t: returns[t] for t in weights},
            self.config.periods_per_year)

    def alerts(self) -> list[dict]:
        portfolio = self._require_portfolio()
        series = None
        if self.price_history:
            try:
                series = self.portfolio_return_series()
            except ValidationError:
                series = None
        return [a.to_dict() for a in alerts_mod.evaluate_alerts(portfolio, series)]

    def stress_tests(self) -> list[dict]:
        return [r.to_dict() for r in
                stress.run_all_scenarios(self._require_portfolio())]

    def stress_scenario(self, name: str) -> dict:
        return stress.apply_asset_class_scenario(
            self._require_portfolio(), name).to_dict()

    def sensitivity(self) -> list[dict]:
        return stress.sensitivity_table(self._require_portfolio())

    def rebalance_plan(self, target_weights: Mapping[str, float]) -> list[dict]:
        trades = portfolio_ops.rebalance_trades(self._require_portfolio(),
                                                target_weights)
        return [t.to_dict() for t in trades]

    def equal_weight_plan(self) -> list[dict]:
        portfolio = self._require_portfolio()
        return self.rebalance_plan(portfolio_ops.equal_weights(portfolio.tickers))

    def optimize(self, objective: str = "max_sharpe",
                 candidates: int = 5000) -> dict:
        returns = self.asset_returns()
        held = {t: returns[t] for t in self._require_portfolio().tickers
                if t in returns}
        if objective == "max_sharpe":
            result = optimizer.max_sharpe_portfolio(
                held, self.config.risk_free_rate, candidates,
                self.config.monte_carlo_seed,
                periods_per_year=self.config.periods_per_year)
        elif objective == "min_volatility":
            result = optimizer.min_volatility_portfolio(
                held, self.config.risk_free_rate, candidates,
                self.config.monte_carlo_seed,
                periods_per_year=self.config.periods_per_year)
        else:
            raise ValidationError(f"unknown objective {objective!r}")
        return result.to_dict()

    def monte_carlo(self, horizon_years: float = 1.0,
                    paths: int | None = None) -> dict[str, float]:
        portfolio = self._require_portfolio()
        series = self.portfolio_return_series()
        drift, vol = simulation.estimate_gbm_parameters(
            series, self.config.periods_per_year)
        result = simulation.monte_carlo_gbm(
            portfolio.total_value, drift, vol, horizon_years,
            paths or self.config.monte_carlo_paths,
            self.config.periods_per_year, self.config.monte_carlo_seed)
        return result.summary()

    def liquidity(self, average_daily_volumes: Mapping[str, float]) -> dict:
        portfolio = self._require_portfolio()
        profiles = liquidity_profiles(portfolio, average_daily_volumes)
        return {"profiles": [p.to_dict() for p in profiles],
                "illiquid_weight_over_5d": illiquid_weight(
                    portfolio, average_daily_volumes)}

    def value_in_currency(self, currency: str) -> dict[str, Any]:
        portfolio = self._require_portfolio()
        return {"currency": currency.upper(),
                "total_value": self.converter.portfolio_value_in(portfolio, currency),
                "exposure": self.converter.currency_exposure(portfolio)}

    def full_report(self, fmt: str = "text") -> str:
        summary = self.summary()
        risk_metrics = self.risk_metrics() if self.price_history else None
        if fmt == "text":
            return reporting.render_text_report(summary, risk_metrics, self.alerts())
        if fmt == "markdown":
            return reporting.render_markdown_report(summary, risk_metrics)
        if fmt == "json":
            return reporting.render_json_report(
                {"summary": summary, "risk": risk_metrics,
                 "alerts": self.alerts(), "stress": self.stress_tests()})
        if fmt == "csv":
            return reporting.positions_csv(summary)
        raise ValidationError(f"unknown report format {fmt!r}")
