"""Long-only portfolio optimisation via deterministic random search.

A seeded Dirichlet sampler explores the weight simplex and keeps the best
candidate for the chosen objective. This is transparent, dependency-free
and reproducible; it is not a quadratic-programming solver.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from .errors import ValidationError
from .portfolio_ops import covariance_matrix, portfolio_variance
from .statistics import mean
from .validation import validate_series


@dataclass(frozen=True)
class OptimizationResult:
    objective: str
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    candidates_evaluated: int

    def to_dict(self) -> dict:
        return {"objective": self.objective, "weights": dict(self.weights),
                "expected_return": self.expected_return,
                "volatility": self.volatility,
                "sharpe_ratio": self.sharpe_ratio,
                "candidates_evaluated": self.candidates_evaluated}


def _prepare(asset_returns: Mapping[str, Sequence[float]],
             periods_per_year: int):
    if len(asset_returns) < 2:
        raise ValidationError("optimisation needs at least 2 assets")
    tickers, cov = covariance_matrix(asset_returns, annualize=periods_per_year)
    expected = {t: mean(validate_series(asset_returns[t], t)) * periods_per_year
                for t in tickers}
    return tickers, cov, expected


def _evaluate(weights: list[float], tickers: list[str], cov, expected,
              risk_free_rate: float) -> tuple[float, float, float]:
    exp_ret = sum(w * expected[t] for w, t in zip(weights, tickers))
    vol = math.sqrt(portfolio_variance(weights, cov))
    sharpe = (exp_ret - risk_free_rate) / vol if vol > 0 else float("-inf")
    return exp_ret, vol, sharpe


def _search(asset_returns, objective: str, risk_free_rate: float,
            candidates: int, seed: int, max_weight: float | None,
            periods_per_year: int) -> OptimizationResult:
    if candidates <= 0:
        raise ValidationError("candidates must be positive")
    if max_weight is not None and not (0 < max_weight <= 1):
        raise ValidationError("max_weight must be in (0, 1]")
    tickers, cov, expected = _prepare(asset_returns, periods_per_year)
    n = len(tickers)
    if max_weight is not None and max_weight * n < 1.0:
        raise ValidationError("max_weight too small to allocate 100%")
    rng = random.Random(seed)
    # Always evaluate the equal-weight portfolio as a baseline candidate.
    candidate_sets: list[list[float]] = [[1.0 / n] * n]
    for _ in range(candidates):
        draws = [rng.expovariate(1.0) for _ in range(n)]
        total = sum(draws)
        candidate_sets.append([d / total for d in draws])
    best: OptimizationResult | None = None
    best_score = float("-inf")
    evaluated = 0
    for weights in candidate_sets:
        if max_weight is not None and max(weights) > max_weight + 1e-12:
            continue
        evaluated += 1
        exp_ret, vol, sharpe = _evaluate(weights, tickers, cov, expected,
                                         risk_free_rate)
        score = sharpe if objective == "max_sharpe" else -vol
        if score > best_score:
            best_score = score
            best = OptimizationResult(
                objective, {t: w for t, w in zip(tickers, weights)},
                exp_ret, vol, sharpe, evaluated)
    if best is None:
        raise ValidationError("no candidate satisfied the constraints; "
                              "increase candidates or relax max_weight")
    return OptimizationResult(best.objective, best.weights, best.expected_return,
                              best.volatility, best.sharpe_ratio, evaluated)


def max_sharpe_portfolio(asset_returns: Mapping[str, Sequence[float]],
                         risk_free_rate: float = 0.0, candidates: int = 5000,
                         seed: int = 42, max_weight: float | None = None,
                         periods_per_year: int = 252) -> OptimizationResult:
    return _search(asset_returns, "max_sharpe", risk_free_rate, candidates,
                   seed, max_weight, periods_per_year)


def min_volatility_portfolio(asset_returns: Mapping[str, Sequence[float]],
                             risk_free_rate: float = 0.0, candidates: int = 5000,
                             seed: int = 42, max_weight: float | None = None,
                             periods_per_year: int = 252) -> OptimizationResult:
    return _search(asset_returns, "min_volatility", risk_free_rate, candidates,
                   seed, max_weight, periods_per_year)


def efficient_frontier(asset_returns: Mapping[str, Sequence[float]],
                       points: int = 10, candidates: int = 5000,
                       seed: int = 42, periods_per_year: int = 252
                       ) -> list[dict[str, float]]:
    """Approximate frontier: best return found within volatility buckets."""
    if points <= 0:
        raise ValidationError("points must be positive")
    tickers, cov, expected = _prepare(asset_returns, periods_per_year)
    rng = random.Random(seed)
    samples: list[tuple[float, float]] = []
    for _ in range(candidates):
        draws = [rng.expovariate(1.0) for _ in tickers]
        total = sum(draws)
        weights = [d / total for d in draws]
        exp_ret, vol, _ = _evaluate(weights, tickers, cov, expected, 0.0)
        samples.append((vol, exp_ret))
    samples.sort()
    frontier: list[dict[str, float]] = []
    best_return = float("-inf")
    for vol, exp_ret in samples:
        if exp_ret > best_return:
            best_return = exp_ret
            frontier.append({"volatility": vol, "expected_return": exp_ret})
    if len(frontier) > points:
        step = len(frontier) / points
        frontier = [frontier[int(i * step)] for i in range(points)]
    return frontier
