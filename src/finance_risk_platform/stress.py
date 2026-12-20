"""Deterministic stress testing with named and custom scenarios."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .errors import ValidationError
from .models import Portfolio
from .validation import require_finite, validate_ticker

# Shocks are fractional price moves applied by asset class.
BUILTIN_SCENARIOS: dict[str, dict[str, float]] = {
    "market_crash_2008": {"equity": -0.40, "bond": 0.05, "commodity": -0.25,
                          "real_estate": -0.30, "crypto": -0.60, "fund": -0.35,
                          "cash": 0.0, "other": -0.20},
    "rate_shock": {"equity": -0.10, "bond": -0.12, "commodity": -0.05,
                   "real_estate": -0.15, "crypto": -0.20, "fund": -0.10,
                   "cash": 0.0, "other": -0.08},
    "inflation_spike": {"equity": -0.08, "bond": -0.10, "commodity": 0.18,
                        "real_estate": 0.04, "crypto": 0.05, "fund": -0.05,
                        "cash": -0.03, "other": 0.0},
    "tech_selloff": {"equity": -0.25, "bond": 0.02, "commodity": -0.02,
                     "real_estate": -0.05, "crypto": -0.35, "fund": -0.18,
                     "cash": 0.0, "other": -0.10},
    "mild_correction": {"equity": -0.10, "bond": 0.01, "commodity": -0.05,
                        "real_estate": -0.06, "crypto": -0.20, "fund": -0.08,
                        "cash": 0.0, "other": -0.05},
    "bull_rally": {"equity": 0.20, "bond": -0.02, "commodity": 0.08,
                   "real_estate": 0.10, "crypto": 0.40, "fund": 0.16,
                   "cash": 0.0, "other": 0.06},
}


@dataclass(frozen=True)
class StressResult:
    scenario: str
    portfolio_value_before: float
    portfolio_value_after: float
    pnl: float
    pnl_pct: float
    position_pnl: dict[str, float]

    def to_dict(self) -> dict:
        return {"scenario": self.scenario,
                "portfolio_value_before": self.portfolio_value_before,
                "portfolio_value_after": self.portfolio_value_after,
                "pnl": self.pnl, "pnl_pct": self.pnl_pct,
                "position_pnl": dict(self.position_pnl)}


def _validate_shock(value: float, name: str) -> float:
    shock = require_finite(value, name)
    if shock <= -1.0:
        raise ValidationError(f"{name} shock must be greater than -100%, got {shock}")
    return shock


def apply_asset_class_scenario(portfolio: Portfolio, scenario: str,
                               shocks: Mapping[str, float] | None = None
                               ) -> StressResult:
    if shocks is None:
        if scenario not in BUILTIN_SCENARIOS:
            raise ValidationError(
                f"unknown scenario {scenario!r}; known: {sorted(BUILTIN_SCENARIOS)}")
        shocks = BUILTIN_SCENARIOS[scenario]
    cleaned = {str(k).lower(): _validate_shock(v, f"shock[{k}]")
               for k, v in shocks.items()}
    position_pnl: dict[str, float] = {}
    for pos in portfolio.positions:
        shock = cleaned.get(pos.asset.asset_class, 0.0)
        position_pnl[pos.ticker] = pos.market_value * shock
    cash_pnl = portfolio.cash * cleaned.get("cash", 0.0)
    before = portfolio.total_value
    pnl = sum(position_pnl.values()) + cash_pnl
    return StressResult(scenario, before, before + pnl, pnl,
                        pnl / before if before else 0.0, position_pnl)


def apply_ticker_scenario(portfolio: Portfolio, name: str,
                          shocks: Mapping[str, float]) -> StressResult:
    cleaned = {validate_ticker(k): _validate_shock(v, f"shock[{k}]")
               for k, v in shocks.items()}
    position_pnl = {pos.ticker: pos.market_value * cleaned.get(pos.ticker, 0.0)
                    for pos in portfolio.positions}
    before = portfolio.total_value
    pnl = sum(position_pnl.values())
    return StressResult(name, before, before + pnl, pnl,
                        pnl / before if before else 0.0, position_pnl)


def uniform_shock(portfolio: Portfolio, shock: float,
                  name: str = "uniform") -> StressResult:
    shock = _validate_shock(shock, "shock")
    return apply_ticker_scenario(
        portfolio, name, {p.ticker: shock for p in portfolio.positions})


def run_all_scenarios(portfolio: Portfolio) -> list[StressResult]:
    results = [apply_asset_class_scenario(portfolio, name)
               for name in BUILTIN_SCENARIOS]
    return sorted(results, key=lambda r: r.pnl)


def worst_case(portfolio: Portfolio) -> StressResult:
    return run_all_scenarios(portfolio)[0]


def sensitivity_table(portfolio: Portfolio,
                      shocks: list[float] | None = None) -> list[dict]:
    levels = shocks if shocks is not None else [-0.30, -0.20, -0.10, -0.05,
                                               0.0, 0.05, 0.10, 0.20]
    rows = []
    for level in levels:
        result = uniform_shock(portfolio, level, f"uniform_{level:+.0%}")
        rows.append({"shock": level, "pnl": result.pnl,
                     "value_after": result.portfolio_value_after})
    return rows
