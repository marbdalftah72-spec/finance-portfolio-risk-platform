"""Risk metrics: volatility, Sharpe/Sortino, VaR/CVaR, drawdown, beta."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .errors import ValidationError
from .returns import TRADING_DAYS, annualized_return, wealth_index
from .statistics import covariance, mean, normal_ppf, percentile, stdev, variance
from .validation import require_probability, validate_series


def volatility(returns: Sequence[float],
               periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised volatility from per-period returns."""
    data = validate_series(returns, "returns", min_length=2)
    return stdev(data) * math.sqrt(periods_per_year)


def downside_deviation(returns: Sequence[float], target: float = 0.0,
                       periods_per_year: int = TRADING_DAYS) -> float:
    data = validate_series(returns, "returns")
    downside = [min(0.0, r - target) ** 2 for r in data]
    return math.sqrt(mean(downside) * periods_per_year)


def sharpe_ratio(returns: Sequence[float], risk_free_rate: float = 0.0,
                 periods_per_year: int = TRADING_DAYS) -> float:
    data = validate_series(returns, "returns", min_length=2)
    vol = volatility(data, periods_per_year)
    if vol == 0:
        raise ValidationError("Sharpe ratio undefined for zero volatility")
    return (annualized_return(data, periods_per_year) - risk_free_rate) / vol


def sortino_ratio(returns: Sequence[float], risk_free_rate: float = 0.0,
                  periods_per_year: int = TRADING_DAYS) -> float:
    data = validate_series(returns, "returns", min_length=2)
    per_period_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    dd = downside_deviation(data, per_period_rf, periods_per_year)
    if dd == 0:
        raise ValidationError("Sortino ratio undefined with no downside returns")
    return (annualized_return(data, periods_per_year) - risk_free_rate) / dd


def calmar_ratio(returns: Sequence[float],
                 periods_per_year: int = TRADING_DAYS) -> float:
    dd = max_drawdown(returns).depth
    if dd == 0:
        raise ValidationError("Calmar ratio undefined with no drawdown")
    return annualized_return(returns, periods_per_year) / dd


def beta(asset_returns: Sequence[float],
         market_returns: Sequence[float]) -> float:
    market_var = variance(validate_series(market_returns, "market", min_length=2))
    if market_var == 0:
        raise ValidationError("beta undefined for a constant market series")
    return covariance(asset_returns, market_returns) / market_var


def alpha(asset_returns: Sequence[float], market_returns: Sequence[float],
          risk_free_rate: float = 0.0,
          periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Jensen's alpha."""
    b = beta(asset_returns, market_returns)
    asset_ann = annualized_return(asset_returns, periods_per_year)
    market_ann = annualized_return(market_returns, periods_per_year)
    return asset_ann - (risk_free_rate + b * (market_ann - risk_free_rate))


def tracking_error(returns: Sequence[float], benchmark: Sequence[float],
                   periods_per_year: int = TRADING_DAYS) -> float:
    diff = _differences(returns, benchmark)
    return stdev(diff) * math.sqrt(periods_per_year)


def information_ratio(returns: Sequence[float], benchmark: Sequence[float],
                      periods_per_year: int = TRADING_DAYS) -> float:
    te = tracking_error(returns, benchmark, periods_per_year)
    if te == 0:
        raise ValidationError("information ratio undefined for zero tracking error")
    active = annualized_return(returns, periods_per_year) - \
        annualized_return(benchmark, periods_per_year)
    return active / te


def _differences(a: Sequence[float], b: Sequence[float]) -> list[float]:
    x = validate_series(a, "returns", min_length=2)
    y = validate_series(b, "benchmark", min_length=2)
    if len(x) != len(y):
        raise ValidationError(f"length mismatch: {len(x)} vs {len(y)}")
    return [u - v for u, v in zip(x, y)]


def historical_var(returns: Sequence[float], confidence: float = 0.95,
                   portfolio_value: float = 1.0) -> float:
    """Historical Value-at-Risk as a positive loss amount/fraction."""
    data = validate_series(returns, "returns", min_length=2)
    conf = require_probability(confidence)
    quantile = percentile(data, 1.0 - conf)
    return max(0.0, -quantile) * portfolio_value


def parametric_var(returns: Sequence[float], confidence: float = 0.95,
                   portfolio_value: float = 1.0) -> float:
    """Gaussian (variance-covariance) VaR as a positive loss."""
    data = validate_series(returns, "returns", min_length=2)
    conf = require_probability(confidence)
    z = normal_ppf(conf)
    return max(0.0, -(mean(data) - z * stdev(data))) * portfolio_value


def conditional_var(returns: Sequence[float], confidence: float = 0.95,
                    portfolio_value: float = 1.0) -> float:
    """Expected shortfall: mean loss beyond the historical VaR quantile."""
    data = validate_series(returns, "returns", min_length=2)
    conf = require_probability(confidence)
    threshold = percentile(data, 1.0 - conf)
    tail = [r for r in data if r <= threshold]
    if not tail:
        tail = [min(data)]
    return max(0.0, -mean(tail)) * portfolio_value


@dataclass(frozen=True)
class Drawdown:
    depth: float          # positive fraction, e.g. 0.25 for -25%
    peak_index: int
    trough_index: int
    recovery_index: int | None


def max_drawdown(returns: Sequence[float]) -> Drawdown:
    data = validate_series(returns, "returns")
    wealth = wealth_index(data)
    peak_value, peak_idx = wealth[0], 0
    worst = Drawdown(0.0, 0, 0, 0)
    for i, value in enumerate(wealth):
        if value > peak_value:
            peak_value, peak_idx = value, i
        depth = 1.0 - value / peak_value if peak_value else 0.0
        if depth > worst.depth:
            worst = Drawdown(depth, peak_idx, i, None)
    if worst.depth == 0:
        return worst
    recovery = None
    peak_value = wealth[worst.peak_index]
    for i in range(worst.trough_index, len(wealth)):
        if wealth[i] >= peak_value * (1.0 - 1e-12):
            recovery = i
            break
    return Drawdown(worst.depth, worst.peak_index, worst.trough_index, recovery)


def drawdown_series(returns: Sequence[float]) -> list[float]:
    wealth = wealth_index(validate_series(returns, "returns"))
    peak, result = wealth[0], []
    for value in wealth[1:]:
        peak = max(peak, value)
        result.append(value / peak - 1.0 if peak else 0.0)
    return result


def ulcer_index(returns: Sequence[float]) -> float:
    dd = drawdown_series(returns)
    return math.sqrt(mean([d * d for d in dd])) if dd else 0.0


def tail_ratio(returns: Sequence[float]) -> float:
    data = validate_series(returns, "returns", min_length=2)
    right = abs(percentile(data, 0.95))
    left = abs(percentile(data, 0.05))
    if left == 0:
        raise ValidationError("tail ratio undefined when 5th percentile is zero")
    return right / left


def risk_report(returns: Sequence[float], risk_free_rate: float = 0.0,
                periods_per_year: int = TRADING_DAYS) -> dict[str, float]:
    data = validate_series(returns, "returns", min_length=2)
    report = {
        "observations": float(len(data)),
        "annualized_return": annualized_return(data, periods_per_year),
        "volatility": volatility(data, periods_per_year),
        "downside_deviation": downside_deviation(data, 0.0, periods_per_year),
        "max_drawdown": max_drawdown(data).depth,
        "ulcer_index": ulcer_index(data),
        "var_95": historical_var(data, 0.95),
        "var_99": historical_var(data, 0.99),
        "cvar_95": conditional_var(data, 0.95),
        "parametric_var_95": parametric_var(data, 0.95),
        "best_period": max(data),
        "worst_period": min(data),
        "positive_periods_pct": sum(1 for r in data if r > 0) / len(data),
    }
    try:
        report["sharpe_ratio"] = sharpe_ratio(data, risk_free_rate, periods_per_year)
    except ValidationError:
        report["sharpe_ratio"] = 0.0
    try:
        report["sortino_ratio"] = sortino_ratio(data, risk_free_rate, periods_per_year)
    except ValidationError:
        report["sortino_ratio"] = 0.0
    return report
