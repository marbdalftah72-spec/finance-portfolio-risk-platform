"""Currency conversion with an explicit, user-supplied rate table.

Rates are quoted as units of the currency per 1 USD (e.g. EUR 0.92).
No network access: the caller owns rate freshness.
"""
from __future__ import annotations

from typing import Mapping

from .errors import ValidationError
from .models import Portfolio
from .validation import require_positive, validate_currency

DEFAULT_RATES_PER_USD: dict[str, float] = {
    "USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 149.0, "CHF": 0.88,
    "CAD": 1.36, "AUD": 1.52, "EGP": 48.0, "SAR": 3.75, "AED": 3.67,
}


class CurrencyConverter:
    def __init__(self, rates_per_usd: Mapping[str, float] | None = None):
        source = dict(DEFAULT_RATES_PER_USD if rates_per_usd is None
                      else rates_per_usd)
        self._rates: dict[str, float] = {}
        for code, rate in source.items():
            self._rates[validate_currency(code)] = require_positive(
                rate, f"rate[{code}]")
        if "USD" not in self._rates:
            self._rates["USD"] = 1.0

    @property
    def currencies(self) -> list[str]:
        return sorted(self._rates)

    def rate(self, from_currency: str, to_currency: str) -> float:
        src, dst = validate_currency(from_currency), validate_currency(to_currency)
        for code in (src, dst):
            if code not in self._rates:
                raise ValidationError(f"no rate available for {code}")
        return self._rates[dst] / self._rates[src]

    def convert(self, amount: float, from_currency: str, to_currency: str) -> float:
        return float(amount) * self.rate(from_currency, to_currency)

    def portfolio_value_in(self, portfolio: Portfolio, target: str) -> float:
        """Total value converted position-by-position into the target."""
        target = validate_currency(target)
        total = self.convert(portfolio.cash, portfolio.base_currency, target)
        for pos in portfolio.positions:
            total += self.convert(pos.market_value, pos.asset.currency, target)
        return total

    def currency_exposure(self, portfolio: Portfolio) -> dict[str, float]:
        """Fraction of invested value denominated in each currency."""
        total = portfolio.invested_value
        if total == 0:
            return {}
        exposure: dict[str, float] = {}
        for pos in portfolio.positions:
            exposure[pos.asset.currency] = (
                exposure.get(pos.asset.currency, 0.0) + pos.market_value / total)
        return dict(sorted(exposure.items(), key=lambda kv: -kv[1]))
