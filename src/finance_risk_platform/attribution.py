"""Return and risk attribution by position."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

from .errors import ValidationError
from .portfolio_ops import covariance_matrix, portfolio_variance
from .statistics import mean
from .validation import validate_series, validate_weights


def contribution_to_return(weights: Mapping[str, float],
                           asset_returns: Mapping[str, float]) -> dict[str, float]:
    """Per-asset contribution w_i * r_i (sums to portfolio return)."""
    cleaned = validate_weights(weights)
    result = {}
    for ticker, w in cleaned.items():
        if ticker not in asset_returns:
            raise ValidationError(f"missing return for {ticker}")
        result[ticker] = w * float(asset_returns[ticker])
    return result


def average_contribution(weights: Mapping[str, float],
                         asset_return_series: Mapping[str, Sequence[float]]
                         ) -> dict[str, float]:
    cleaned = validate_weights(weights)
    return {t: w * mean(validate_series(asset_return_series[t], t))
            for t, w in cleaned.items()}


def marginal_risk_contributions(weights: Mapping[str, float],
                                asset_return_series: Mapping[str, Sequence[float]],
                                periods_per_year: int = 252) -> dict[str, float]:
    """Marginal contribution to volatility: (Sigma w)_i / sigma_p."""
    cleaned = validate_weights(weights)
    tickers, cov = covariance_matrix(
        {t: asset_return_series[t] for t in cleaned}, annualize=periods_per_year)
    w = [cleaned[t] for t in tickers]
    sigma = math.sqrt(portfolio_variance(w, cov))
    if sigma == 0:
        raise ValidationError("portfolio volatility is zero")
    result = {}
    for i, ticker in enumerate(tickers):
        sigma_w_i = sum(cov[i][j] * w[j] for j in range(len(tickers)))
        result[ticker] = sigma_w_i / sigma
    return result


def component_risk_contributions(weights: Mapping[str, float],
                                 asset_return_series: Mapping[str, Sequence[float]],
                                 periods_per_year: int = 252) -> dict[str, float]:
    """Component contributions w_i * MCTR_i; they sum to portfolio volatility."""
    cleaned = validate_weights(weights)
    marginal = marginal_risk_contributions(cleaned, asset_return_series,
                                           periods_per_year)
    return {t: cleaned[t] * marginal[t] for t in cleaned}


def percentage_risk_contributions(weights: Mapping[str, float],
                                  asset_return_series: Mapping[str, Sequence[float]],
                                  periods_per_year: int = 252) -> dict[str, float]:
    components = component_risk_contributions(weights, asset_return_series,
                                              periods_per_year)
    total = sum(components.values())
    if total == 0:
        raise ValidationError("total risk contribution is zero")
    return {t: v / total for t, v in components.items()}


def attribution_report(weights: Mapping[str, float],
                       asset_return_series: Mapping[str, Sequence[float]],
                       periods_per_year: int = 252) -> list[dict]:
    cleaned = validate_weights(weights)
    avg = average_contribution(cleaned, asset_return_series)
    pct_risk = percentage_risk_contributions(cleaned, asset_return_series,
                                             periods_per_year)
    rows = [{"ticker": t, "weight": cleaned[t],
             "avg_period_contribution": avg[t],
             "risk_contribution_pct": pct_risk[t]} for t in cleaned]
    return sorted(rows, key=lambda r: -r["risk_contribution_pct"])
