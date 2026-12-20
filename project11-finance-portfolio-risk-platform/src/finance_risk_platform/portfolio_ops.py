"""Portfolio construction: rebalancing, drift, covariance, variance."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .errors import ValidationError
from .models import Portfolio
from .statistics import covariance, mean
from .validation import validate_series, validate_ticker, validate_weights


@dataclass(frozen=True)
class Trade:
    ticker: str
    side: str            # "buy" or "sell"
    value: float         # positive currency amount
    quantity: float | None = None

    def to_dict(self) -> dict:
        return {"ticker": self.ticker, "side": self.side,
                "value": self.value, "quantity": self.quantity}


def weight_drift(current: Mapping[str, float],
                 target: Mapping[str, float]) -> dict[str, float]:
    tickers = sorted(set(current) | set(target))
    return {t: current.get(t, 0.0) - target.get(t, 0.0) for t in tickers}


def max_drift(current: Mapping[str, float], target: Mapping[str, float]) -> float:
    drift = weight_drift(current, target)
    return max((abs(v) for v in drift.values()), default=0.0)


def needs_rebalance(current: Mapping[str, float], target: Mapping[str, float],
                    tolerance: float = 0.05) -> bool:
    if tolerance < 0:
        raise ValidationError("tolerance must be non-negative")
    return max_drift(current, target) > tolerance


def rebalance_trades(portfolio: Portfolio, target_weights: Mapping[str, float],
                     *, min_trade_value: float = 0.0) -> list[Trade]:
    """Trades (by value, and quantity when a price is known) to reach target."""
    targets = validate_weights(target_weights)
    total = portfolio.total_value
    if total <= 0:
        raise ValidationError("portfolio total value must be positive to rebalance")
    current = {p.ticker: p.market_value for p in portfolio.positions}
    trades: list[Trade] = []
    for ticker in sorted(set(current) | set(targets)):
        desired = targets.get(ticker, 0.0) * total
        delta = desired - current.get(ticker, 0.0)
        if abs(delta) <= max(min_trade_value, 1e-9):
            continue
        pos = portfolio.position(ticker) if ticker != "CASH" else None
        quantity = abs(delta) / pos.current_price if pos else None
        trades.append(Trade(ticker, "buy" if delta > 0 else "sell",
                            abs(delta), quantity))
    # Sells first so buys can be funded from proceeds.
    trades.sort(key=lambda t: (t.side != "sell", -t.value))
    return trades


def covariance_matrix(asset_returns: Mapping[str, Sequence[float]],
                      *, annualize: int | None = None
                      ) -> tuple[list[str], list[list[float]]]:
    tickers = sorted(asset_returns)
    if not tickers:
        raise ValidationError("asset_returns must not be empty")
    series = {t: validate_series(asset_returns[t], t, min_length=2) for t in tickers}
    lengths = {len(s) for s in series.values()}
    if len(lengths) != 1:
        raise ValidationError(f"return series lengths differ: {sorted(lengths)}")
    factor = float(annualize) if annualize else 1.0
    matrix = [[covariance(series[a], series[b]) * factor for b in tickers]
              for a in tickers]
    return tickers, matrix


def correlation_matrix(asset_returns: Mapping[str, Sequence[float]]
                       ) -> tuple[list[str], list[list[float]]]:
    from .statistics import correlation
    tickers = sorted(asset_returns)
    if not tickers:
        raise ValidationError("asset_returns must not be empty")
    matrix = [[1.0 if a == b else correlation(asset_returns[a], asset_returns[b])
               for b in tickers] for a in tickers]
    return tickers, matrix


def portfolio_variance(weights: Sequence[float],
                       cov_matrix: Sequence[Sequence[float]]) -> float:
    w = validate_series(weights, "weights")
    n = len(w)
    if len(cov_matrix) != n or any(len(row) != n for row in cov_matrix):
        raise ValidationError("covariance matrix shape does not match weights")
    total = 0.0
    for i in range(n):
        for j in range(n):
            total += w[i] * w[j] * float(cov_matrix[i][j])
    return max(total, 0.0)


def portfolio_volatility(weights: Sequence[float],
                         cov_matrix: Sequence[Sequence[float]]) -> float:
    return math.sqrt(portfolio_variance(weights, cov_matrix))


def expected_portfolio_return(weights: Mapping[str, float],
                              expected_returns: Mapping[str, float]) -> float:
    total = 0.0
    for ticker, w in weights.items():
        if ticker not in expected_returns:
            raise ValidationError(f"missing expected return for {ticker}")
        total += w * float(expected_returns[ticker])
    return total


def equal_weights(tickers: Sequence[str]) -> dict[str, float]:
    cleaned = [validate_ticker(t) for t in tickers]
    if not cleaned:
        raise ValidationError("tickers must not be empty")
    if len(set(cleaned)) != len(cleaned):
        raise ValidationError("duplicate tickers")
    return {t: 1.0 / len(cleaned) for t in cleaned}


def inverse_volatility_weights(asset_returns: Mapping[str, Sequence[float]]
                               ) -> dict[str, float]:
    from .statistics import stdev
    raw: dict[str, float] = {}
    for ticker, series in asset_returns.items():
        vol = stdev(validate_series(series, ticker, min_length=2))
        if vol == 0:
            raise ValidationError(f"{ticker} has zero volatility")
        raw[validate_ticker(ticker)] = 1.0 / vol
    total = sum(raw.values())
    return {t: v / total for t, v in raw.items()}


def average_pairwise_correlation(asset_returns: Mapping[str, Sequence[float]]) -> float:
    tickers, matrix = correlation_matrix(asset_returns)
    values = [matrix[i][j] for i in range(len(tickers))
              for j in range(i + 1, len(tickers))]
    return mean(values) if values else 1.0
