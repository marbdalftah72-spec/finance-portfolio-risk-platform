"""Seeded Monte Carlo simulation (geometric Brownian motion + bootstrap)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

from .errors import ValidationError
from .statistics import mean, percentile, stdev
from .validation import require_positive, validate_series


@dataclass(frozen=True)
class SimulationResult:
    paths: int
    horizon_periods: int
    initial_value: float
    terminal_values: list[float]

    @property
    def mean_terminal(self) -> float:
        return mean(self.terminal_values)

    @property
    def median_terminal(self) -> float:
        return percentile(self.terminal_values, 0.5)

    def percentile_terminal(self, q: float) -> float:
        return percentile(self.terminal_values, q)

    @property
    def probability_of_loss(self) -> float:
        return sum(1 for v in self.terminal_values
                   if v < self.initial_value) / len(self.terminal_values)

    def value_at_risk(self, confidence: float = 0.95) -> float:
        return max(0.0, self.initial_value
                   - percentile(self.terminal_values, 1.0 - confidence))

    def summary(self) -> dict[str, float]:
        return {
            "paths": float(self.paths),
            "horizon_periods": float(self.horizon_periods),
            "initial_value": self.initial_value,
            "mean_terminal": self.mean_terminal,
            "median_terminal": self.median_terminal,
            "p05_terminal": self.percentile_terminal(0.05),
            "p95_terminal": self.percentile_terminal(0.95),
            "probability_of_loss": self.probability_of_loss,
            "var_95": self.value_at_risk(0.95),
        }


def _validate_sim_args(paths: int, horizon: int, initial_value: float) -> float:
    if not isinstance(paths, int) or paths <= 0:
        raise ValidationError("paths must be a positive integer")
    if not isinstance(horizon, int) or horizon <= 0:
        raise ValidationError("horizon must be a positive integer")
    return require_positive(initial_value, "initial_value")


def monte_carlo_gbm(initial_value: float, annual_drift: float,
                    annual_volatility: float, horizon_years: float = 1.0,
                    paths: int = 1000, steps_per_year: int = 252,
                    seed: int | None = 42) -> SimulationResult:
    """GBM paths; drift/volatility are annualised."""
    if annual_volatility < 0:
        raise ValidationError("annual_volatility must be non-negative")
    if horizon_years <= 0 or steps_per_year <= 0:
        raise ValidationError("horizon_years and steps_per_year must be positive")
    steps = max(1, round(horizon_years * steps_per_year))
    _validate_sim_args(paths, steps, initial_value)
    rng = random.Random(seed)
    dt = horizon_years / steps
    drift_term = (annual_drift - 0.5 * annual_volatility ** 2) * dt
    vol_term = annual_volatility * math.sqrt(dt)
    terminals: list[float] = []
    for _ in range(paths):
        log_growth = sum(drift_term + vol_term * rng.gauss(0.0, 1.0)
                         for _ in range(steps))
        terminals.append(initial_value * math.exp(log_growth))
    return SimulationResult(paths, steps, float(initial_value), terminals)


def bootstrap_simulation(returns: Sequence[float], initial_value: float,
                         horizon_periods: int = 252, paths: int = 1000,
                         seed: int | None = 42) -> SimulationResult:
    """Resample historical per-period returns with replacement."""
    data = validate_series(returns, "returns", min_length=2)
    _validate_sim_args(paths, horizon_periods, initial_value)
    rng = random.Random(seed)
    terminals = []
    for _ in range(paths):
        value = float(initial_value)
        for _ in range(horizon_periods):
            value *= (1.0 + rng.choice(data))
        terminals.append(value)
    return SimulationResult(paths, horizon_periods, float(initial_value), terminals)


def estimate_gbm_parameters(returns: Sequence[float],
                            periods_per_year: int = 252) -> tuple[float, float]:
    """Annualised (drift, volatility) estimated from per-period returns."""
    data = validate_series(returns, "returns", min_length=2)
    vol = stdev(data) * math.sqrt(periods_per_year)
    drift = mean(data) * periods_per_year
    return drift, vol
