"""Benchmark-relative analysis: capture ratios, active return, appraisal."""
from __future__ import annotations

import math
from typing import Sequence

from .errors import ValidationError
from .returns import TRADING_DAYS, annualized_return, cumulative_return
from .risk import alpha, beta, information_ratio, tracking_error
from .statistics import mean, stdev
from .validation import validate_series


def _aligned(a: Sequence[float], b: Sequence[float]) -> tuple[list[float], list[float]]:
    x = validate_series(a, "returns", min_length=2)
    y = validate_series(b, "benchmark", min_length=2)
    if len(x) != len(y):
        raise ValidationError(f"length mismatch: {len(x)} vs {len(y)}")
    return x, y


def active_return(returns: Sequence[float], benchmark: Sequence[float],
                  periods_per_year: int = TRADING_DAYS) -> float:
    x, y = _aligned(returns, benchmark)
    return annualized_return(x, periods_per_year) - \
        annualized_return(y, periods_per_year)


def up_capture(returns: Sequence[float], benchmark: Sequence[float]) -> float:
    x, y = _aligned(returns, benchmark)
    up = [(a, b) for a, b in zip(x, y) if b > 0]
    if not up:
        raise ValidationError("benchmark has no positive periods")
    bench = cumulative_return([b for _, b in up])
    if bench == 0:
        raise ValidationError("benchmark up-period return is zero")
    return cumulative_return([a for a, _ in up]) / bench


def down_capture(returns: Sequence[float], benchmark: Sequence[float]) -> float:
    x, y = _aligned(returns, benchmark)
    down = [(a, b) for a, b in zip(x, y) if b < 0]
    if not down:
        raise ValidationError("benchmark has no negative periods")
    bench = cumulative_return([b for _, b in down])
    if bench == 0:
        raise ValidationError("benchmark down-period return is zero")
    return cumulative_return([a for a, _ in down]) / bench


def batting_average(returns: Sequence[float], benchmark: Sequence[float]) -> float:
    x, y = _aligned(returns, benchmark)
    return sum(1 for a, b in zip(x, y) if a > b) / len(x)


def appraisal_ratio(returns: Sequence[float], benchmark: Sequence[float],
                    risk_free_rate: float = 0.0,
                    periods_per_year: int = TRADING_DAYS) -> float:
    """Alpha divided by residual (unsystematic) risk, annualised."""
    x, y = _aligned(returns, benchmark)
    b = beta(x, y)
    per_period_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    residuals = [(a - per_period_rf) - b * (m - per_period_rf)
                 for a, m in zip(x, y)]
    residual_vol = stdev(residuals) * math.sqrt(periods_per_year)
    if residual_vol == 0:
        raise ValidationError("appraisal ratio undefined for zero residual risk")
    return alpha(x, y, risk_free_rate, periods_per_year) / residual_vol


def benchmark_report(returns: Sequence[float], benchmark: Sequence[float],
                     risk_free_rate: float = 0.0,
                     periods_per_year: int = TRADING_DAYS) -> dict[str, float]:
    x, y = _aligned(returns, benchmark)
    report = {
        "beta": beta(x, y),
        "alpha": alpha(x, y, risk_free_rate, periods_per_year),
        "active_return": active_return(x, y, periods_per_year),
        "tracking_error": tracking_error(x, y, periods_per_year),
        "batting_average": batting_average(x, y),
        "portfolio_cumulative": cumulative_return(x),
        "benchmark_cumulative": cumulative_return(y),
    }
    for key, fn in (("information_ratio",
                     lambda: information_ratio(x, y, periods_per_year)),
                    ("up_capture", lambda: up_capture(x, y)),
                    ("down_capture", lambda: down_capture(x, y)),
                    ("appraisal_ratio",
                     lambda: appraisal_ratio(x, y, risk_free_rate, periods_per_year))):
        try:
            report[key] = fn()
        except ValidationError:
            report[key] = 0.0
    return report
