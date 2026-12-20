"""Rule-based risk alerts over a portfolio and its return history."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .diversification import concentration_ratio, largest_position
from .models import Portfolio
from .risk import historical_var, max_drawdown, volatility


@dataclass(frozen=True)
class Alert:
    level: str      # "info" | "warning" | "critical"
    code: str
    message: str

    def to_dict(self) -> dict:
        return {"level": self.level, "code": self.code, "message": self.message}


@dataclass(frozen=True)
class AlertThresholds:
    max_single_position: float = 0.30
    max_top3_concentration: float = 0.70
    max_sector_weight: float = 0.45
    max_annual_volatility: float = 0.35
    max_drawdown: float = 0.25
    max_var_95: float = 0.04
    min_cash_weight: float = 0.0


def evaluate_alerts(portfolio: Portfolio,
                    returns: Sequence[float] | None = None,
                    thresholds: AlertThresholds | None = None) -> list[Alert]:
    limits = thresholds or AlertThresholds()
    alerts: list[Alert] = []
    invested_weights = {p.ticker: p.market_value / portfolio.invested_value
                        for p in portfolio.positions} \
        if portfolio.invested_value else {}
    if invested_weights:
        ticker, weight = largest_position(invested_weights)
        if weight > limits.max_single_position:
            alerts.append(Alert(
                "critical" if weight > limits.max_single_position * 1.5 else "warning",
                "single_position_concentration",
                f"{ticker} is {weight:.1%} of invested value "
                f"(limit {limits.max_single_position:.1%})"))
        top3 = concentration_ratio(invested_weights, 3)
        if top3 > limits.max_top3_concentration:
            alerts.append(Alert("warning", "top3_concentration",
                                f"Top 3 positions are {top3:.1%} of invested value"))
        for sector, sector_weight in portfolio.allocation_by("sector").items():
            if sector_weight > limits.max_sector_weight:
                alerts.append(Alert("warning", "sector_concentration",
                                    f"Sector {sector} is {sector_weight:.1%} "
                                    f"of invested value"))
    if portfolio.total_value and limits.min_cash_weight > 0:
        cash_weight = portfolio.cash / portfolio.total_value
        if cash_weight < limits.min_cash_weight:
            alerts.append(Alert("info", "low_cash",
                                f"Cash is {cash_weight:.1%} of portfolio value"))
    if portfolio.cash < 0:
        alerts.append(Alert("critical", "negative_cash",
                            "Cash balance is negative (margin in use)"))
    if returns is not None and len(returns) >= 2:
        vol = volatility(returns)
        if vol > limits.max_annual_volatility:
            alerts.append(Alert("warning", "high_volatility",
                                f"Annualised volatility {vol:.1%} exceeds "
                                f"{limits.max_annual_volatility:.1%}"))
        dd = max_drawdown(returns).depth
        if dd > limits.max_drawdown:
            alerts.append(Alert("critical", "deep_drawdown",
                                f"Maximum drawdown {dd:.1%} exceeds "
                                f"{limits.max_drawdown:.1%}"))
        var = historical_var(returns, 0.95)
        if var > limits.max_var_95:
            alerts.append(Alert("warning", "high_var",
                                f"Daily VaR(95) {var:.2%} exceeds "
                                f"{limits.max_var_95:.2%}"))
    if not alerts:
        alerts.append(Alert("info", "all_clear",
                            "No risk thresholds breached"))
    return alerts
