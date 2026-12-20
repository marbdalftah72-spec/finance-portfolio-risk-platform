"""Liquidity analysis: days-to-liquidate and liquidation haircuts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .errors import ValidationError
from .models import Portfolio
from .validation import require_non_negative, require_positive, validate_ticker


@dataclass(frozen=True)
class LiquidityProfile:
    ticker: str
    market_value: float
    average_daily_volume_value: float
    days_to_liquidate: float
    participation_rate: float

    @property
    def is_liquid(self) -> bool:
        return self.days_to_liquidate <= 1.0

    def to_dict(self) -> dict:
        return {"ticker": self.ticker, "market_value": self.market_value,
                "average_daily_volume_value": self.average_daily_volume_value,
                "days_to_liquidate": self.days_to_liquidate,
                "participation_rate": self.participation_rate,
                "is_liquid": self.is_liquid}


def days_to_liquidate(market_value: float, average_daily_volume_value: float,
                      participation_rate: float = 0.20) -> float:
    """Days to exit assuming we trade at most `participation_rate` of ADV."""
    value = abs(require_non_negative(abs(market_value), "market_value"))
    adv = require_positive(average_daily_volume_value, "average_daily_volume_value")
    if not 0 < participation_rate <= 1:
        raise ValidationError("participation_rate must be in (0, 1]")
    return value / (adv * participation_rate)


def liquidity_profiles(portfolio: Portfolio,
                       average_daily_volumes: Mapping[str, float],
                       participation_rate: float = 0.20) -> list[LiquidityProfile]:
    profiles = []
    for pos in portfolio.positions:
        ticker = validate_ticker(pos.ticker)
        if ticker not in average_daily_volumes:
            raise ValidationError(f"missing average daily volume for {ticker}")
        adv = float(average_daily_volumes[ticker])
        profiles.append(LiquidityProfile(
            ticker, pos.market_value, adv,
            days_to_liquidate(pos.market_value, adv, participation_rate),
            participation_rate))
    return sorted(profiles, key=lambda p: -p.days_to_liquidate)


def liquidation_value(portfolio: Portfolio, haircut_pct: float = 0.02) -> float:
    """Cash + invested value after a uniform liquidation haircut."""
    if not 0 <= haircut_pct < 1:
        raise ValidationError("haircut_pct must be in [0, 1)")
    return portfolio.cash + portfolio.invested_value * (1.0 - haircut_pct)


def illiquid_weight(portfolio: Portfolio,
                    average_daily_volumes: Mapping[str, float],
                    max_days: float = 5.0,
                    participation_rate: float = 0.20) -> float:
    """Fraction of invested value needing more than `max_days` to exit."""
    if portfolio.invested_value == 0:
        return 0.0
    profiles = liquidity_profiles(portfolio, average_daily_volumes,
                                  participation_rate)
    illiquid = sum(p.market_value for p in profiles
                   if p.days_to_liquidate > max_days)
    return illiquid / portfolio.invested_value
