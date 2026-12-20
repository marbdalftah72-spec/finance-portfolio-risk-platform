"""Return calculations: simple, log, cumulative, annualised, rolling."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

from .errors import ValidationError
from .statistics import mean
from .validation import require_positive, validate_prices, validate_series

TRADING_DAYS = 252


def simple_returns(prices: Sequence[float]) -> list[float]:
    data = validate_prices(prices)
    if len(data) < 2:
        raise ValidationError("need at least 2 prices to compute returns")
    return [data[i] / data[i - 1] - 1.0 for i in range(1, len(data))]


def log_returns(prices: Sequence[float]) -> list[float]:
    data = validate_prices(prices)
    if len(data) < 2:
        raise ValidationError("need at least 2 prices to compute returns")
    return [math.log(data[i] / data[i - 1]) for i in range(1, len(data))]


def cumulative_return(returns: Sequence[float]) -> float:
    data = validate_series(returns, "returns")
    growth = 1.0
    for r in data:
        if r <= -1.0:
            raise ValidationError(f"return {r} implies total loss or worse")
        growth *= (1.0 + r)
    return growth - 1.0


def wealth_index(returns: Sequence[float], start: float = 1.0) -> list[float]:
    require_positive(start, "start")
    data = validate_series(returns, "returns")
    index = [float(start)]
    for r in data:
        index.append(index[-1] * (1.0 + r))
    return index


def annualized_return(returns: Sequence[float],
                      periods_per_year: int = TRADING_DAYS) -> float:
    data = validate_series(returns, "returns")
    if periods_per_year <= 0:
        raise ValidationError("periods_per_year must be positive")
    total = cumulative_return(data)
    years = len(data) / periods_per_year
    return (1.0 + total) ** (1.0 / years) - 1.0


def arithmetic_annualized_return(returns: Sequence[float],
                                 periods_per_year: int = TRADING_DAYS) -> float:
    return mean(validate_series(returns, "returns")) * periods_per_year


def excess_returns(returns: Sequence[float],
                   risk_free_rate: float,
                   periods_per_year: int = TRADING_DAYS) -> list[float]:
    """Per-period excess returns given an annual risk-free rate."""
    data = validate_series(returns, "returns")
    per_period = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    return [r - per_period for r in data]


def rolling_returns(returns: Sequence[float], window: int) -> list[float]:
    data = validate_series(returns, "returns")
    if window <= 0 or window > len(data):
        raise ValidationError(f"window must be in 1..{len(data)}, got {window}")
    return [cumulative_return(data[i:i + window])
            for i in range(len(data) - window + 1)]


def portfolio_returns(weights: Mapping[str, float],
                      asset_returns: Mapping[str, Sequence[float]]) -> list[float]:
    """Weighted sum of aligned asset return series (fixed weights)."""
    if not weights:
        raise ValidationError("weights must not be empty")
    lengths = set()
    for ticker in weights:
        if ticker not in asset_returns:
            raise ValidationError(f"missing return series for {ticker}")
        lengths.add(len(asset_returns[ticker]))
    if len(lengths) != 1:
        raise ValidationError(f"return series lengths differ: {sorted(lengths)}")
    n = lengths.pop()
    return [sum(weights[t] * asset_returns[t][i] for t in weights)
            for i in range(n)]


def convert_log_to_simple(log_rets: Sequence[float]) -> list[float]:
    return [math.expm1(r) for r in validate_series(log_rets, "log_returns")]


def convert_simple_to_log(simple_rets: Sequence[float]) -> list[float]:
    result = []
    for r in validate_series(simple_rets, "simple_returns"):
        if r <= -1.0:
            raise ValidationError(f"return {r} has no logarithm")
        result.append(math.log1p(r))
    return result
