"""Deterministic demo portfolio and synthetic price history.

Synthetic data only: seeded pseudo-random walks, clearly not market data.
"""
from __future__ import annotations

import random

from .models import Asset, Portfolio, Position

_DEMO_ASSETS = [
    # ticker, name, class, sector, qty, avg cost, price, drift, vol
    ("ACME", "Acme Technologies", "equity", "Technology", 120, 145.0, 182.50, 0.0006, 0.018),
    ("GLOB", "Globex Financial", "equity", "Financials", 200, 62.0, 71.25, 0.0003, 0.013),
    ("HLTH", "Helix Health", "equity", "Healthcare", 90, 210.0, 196.40, 0.0002, 0.015),
    ("BNDX", "Aggregate Bond Fund", "bond", "Fixed Income", 300, 98.0, 101.30, 0.0001, 0.004),
    ("GLDX", "Gold Trust", "commodity", "Commodities", 60, 170.0, 205.75, 0.0002, 0.011),
    ("REIT", "Metro Property Trust", "real_estate", "Real Estate", 150, 84.0, 79.60, 0.0002, 0.014),
]


def demo_portfolio() -> Portfolio:
    positions = [
        Position(Asset(t, name, cls, sector), qty, cost, price)
        for t, name, cls, sector, qty, cost, price, _, _ in _DEMO_ASSETS
    ]
    return Portfolio(name="Demo Balanced Portfolio", base_currency="USD",
                     cash=8500.0, positions=positions)


def demo_price_history(days: int = 260, seed: int = 7) -> dict[str, list[float]]:
    """Seeded synthetic daily prices ending near each current price."""
    rng = random.Random(seed)
    history: dict[str, list[float]] = {}
    for ticker, _n, _c, _s, _q, _cost, price, drift, vol in _DEMO_ASSETS:
        # Walk backwards from today's price so the last point matches.
        prices = [price]
        for _ in range(days - 1):
            daily = rng.gauss(drift, vol)
            prices.append(prices[-1] / (1.0 + daily))
        history[ticker] = list(reversed(prices))
    # A synthetic benchmark series.
    bench = [4200.0]
    for _ in range(days - 1):
        bench.append(bench[-1] / (1.0 + rng.gauss(0.00035, 0.010)))
    history["BENCH"] = list(reversed(bench))
    return history
