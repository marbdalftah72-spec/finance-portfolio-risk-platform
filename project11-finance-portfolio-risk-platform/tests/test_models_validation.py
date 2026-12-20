import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finance_risk_platform.errors import ValidationError
from finance_risk_platform.models import Asset, Portfolio, Position, Transaction
from finance_risk_platform.validation import (
    normalize_weights, validate_currency, validate_ticker, validate_weights)


def make_portfolio():
    return Portfolio("Test", "USD", cash=1000.0, positions=[
        Position(Asset("AAA", "Alpha", "equity", "Technology"), 10, 90.0, 100.0),
        Position(Asset("BBB", "Beta Bonds", "bond", "Fixed Income"), 20, 50.0, 45.0),
    ])


class TestValidation(unittest.TestCase):
    def test_ticker_normalised(self):
        self.assertEqual(validate_ticker(" aapl "), "AAPL")

    def test_ticker_rejects_bad(self):
        with self.assertRaises(ValidationError):
            validate_ticker("bad ticker!")

    def test_currency(self):
        self.assertEqual(validate_currency("eur"), "EUR")
        with self.assertRaises(ValidationError):
            validate_currency("EURO")

    def test_weights_must_sum_to_one(self):
        with self.assertRaises(ValidationError):
            validate_weights({"AAA": 0.5, "BBB": 0.4})

    def test_weights_reject_negative_long_only(self):
        with self.assertRaises(ValidationError):
            validate_weights({"AAA": 1.2, "BBB": -0.2})

    def test_normalize_weights(self):
        result = normalize_weights({"AAA": 3, "BBB": 1})
        self.assertAlmostEqual(result["AAA"], 0.75)
        self.assertAlmostEqual(sum(result.values()), 1.0)


class TestModels(unittest.TestCase):
    def test_asset_class_validated(self):
        with self.assertRaises(ValidationError):
            Asset("AAA", "Alpha", "spaceship")

    def test_position_values(self):
        pos = Position(Asset("AAA", "Alpha"), 10, 90.0, 100.0)
        self.assertEqual(pos.market_value, 1000.0)
        self.assertEqual(pos.unrealized_pnl, 100.0)
        self.assertAlmostEqual(pos.unrealized_pnl_pct, 100.0 / 900.0)

    def test_position_rejects_negative_price(self):
        with self.assertRaises(ValidationError):
            Position(Asset("AAA", "Alpha"), 10, 90.0, -1.0)

    def test_portfolio_totals(self):
        p = make_portfolio()
        self.assertEqual(p.invested_value, 1900.0)
        self.assertEqual(p.total_value, 2900.0)
        self.assertEqual(p.unrealized_pnl, 0.0)  # +100 and -100

    def test_portfolio_weights_include_cash(self):
        weights = make_portfolio().weights()
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertIn("CASH", weights)

    def test_allocation_by_sector(self):
        alloc = make_portfolio().allocation_by("sector")
        self.assertAlmostEqual(alloc["Technology"], 1000.0 / 1900.0)

    def test_duplicate_position_rejected(self):
        with self.assertRaises(ValidationError):
            Portfolio("X", positions=[
                Position(Asset("AAA", "A"), 1, 1, 1),
                Position(Asset("AAA", "A again"), 1, 1, 1)])

    def test_buy_transaction_updates_cash_and_cost(self):
        p = make_portfolio()
        p.apply_transaction(Transaction("AAA", "buy", 10, 110.0, date(2026, 1, 5)))
        pos = p.position("AAA")
        self.assertEqual(pos.quantity, 20)
        self.assertAlmostEqual(pos.average_cost, 100.0)  # (900+1100)/20
        self.assertEqual(p.cash, 1000.0 - 1100.0)

    def test_sell_to_zero_removes_position(self):
        p = make_portfolio()
        result = p.apply_transaction(
            Transaction("BBB", "sell", 20, 45.0, date(2026, 1, 5)))
        self.assertIsNone(result)
        self.assertIsNone(p.position("BBB"))
        self.assertEqual(p.cash, 1000.0 + 900.0)

    def test_new_position_requires_asset_metadata(self):
        p = make_portfolio()
        with self.assertRaises(ValidationError):
            p.apply_transaction(Transaction("CCC", "buy", 1, 10.0))

    def test_transaction_cash_flow_with_fees(self):
        buy = Transaction("AAA", "buy", 10, 100.0, fees=5.0)
        sell = Transaction("AAA", "sell", 10, 100.0, fees=5.0)
        self.assertEqual(buy.net_cash_flow, -1005.0)
        self.assertEqual(sell.net_cash_flow, 995.0)

    def test_mark_to_market(self):
        p = make_portfolio()
        p.mark_to_market({"AAA": 120.0})
        self.assertEqual(p.position("AAA").market_value, 1200.0)

    def test_portfolio_dict_round_trip(self):
        p = make_portfolio()
        restored = Portfolio.from_dict(p.to_dict())
        self.assertEqual(restored.total_value, p.total_value)
        self.assertEqual(restored.tickers, p.tickers)


if __name__ == "__main__":
    unittest.main()
