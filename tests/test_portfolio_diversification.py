import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finance_risk_platform import diversification as div
from finance_risk_platform import portfolio_ops as ops
from finance_risk_platform.errors import ValidationError
from finance_risk_platform.models import Asset, Portfolio, Position

ASSET_RETURNS = {
    "AAA": [0.01, -0.02, 0.015, 0.005, -0.01, 0.02],
    "BBB": [0.002, 0.001, -0.001, 0.002, 0.0, 0.001],
    "CCC": [-0.01, 0.02, -0.015, 0.01, 0.005, -0.02],
}


def make_portfolio():
    return Portfolio("Test", cash=0.0, positions=[
        Position(Asset("AAA", "Alpha"), 10, 90.0, 100.0),   # 1000
        Position(Asset("BBB", "Beta", "bond"), 20, 50.0, 50.0),  # 1000
    ])


class TestPortfolioOps(unittest.TestCase):
    def test_weight_drift_and_rebalance_flag(self):
        drift = ops.weight_drift({"AAA": 0.8, "BBB": 0.2},
                                 {"AAA": 0.5, "BBB": 0.5})
        self.assertAlmostEqual(drift["AAA"], 0.3)
        self.assertTrue(ops.needs_rebalance({"AAA": 0.8}, {"AAA": 0.5}, 0.05))
        self.assertFalse(ops.needs_rebalance({"AAA": 0.52}, {"AAA": 0.5}, 0.05))

    def test_rebalance_trades_reach_target(self):
        trades = ops.rebalance_trades(make_portfolio(),
                                      {"AAA": 0.75, "BBB": 0.25})
        by_ticker = {t.ticker: t for t in trades}
        self.assertEqual(by_ticker["AAA"].side, "buy")
        self.assertAlmostEqual(by_ticker["AAA"].value, 500.0)
        self.assertAlmostEqual(by_ticker["AAA"].quantity, 5.0)
        self.assertEqual(by_ticker["BBB"].side, "sell")
        # Sells are ordered before buys.
        self.assertEqual(trades[0].side, "sell")

    def test_rebalance_no_trades_when_on_target(self):
        self.assertEqual(ops.rebalance_trades(
            make_portfolio(), {"AAA": 0.5, "BBB": 0.5}), [])

    def test_covariance_matrix_symmetric(self):
        tickers, matrix = ops.covariance_matrix(ASSET_RETURNS)
        self.assertEqual(tickers, ["AAA", "BBB", "CCC"])
        self.assertAlmostEqual(matrix[0][1], matrix[1][0])
        self.assertGreater(matrix[0][0], 0)

    def test_correlation_matrix_diagonal_one(self):
        _, matrix = ops.correlation_matrix(ASSET_RETURNS)
        for i in range(3):
            self.assertEqual(matrix[i][i], 1.0)

    def test_portfolio_variance_single_asset(self):
        _, cov = ops.covariance_matrix({"AAA": ASSET_RETURNS["AAA"]})
        self.assertAlmostEqual(ops.portfolio_variance([1.0], cov), cov[0][0])

    def test_equal_weights(self):
        weights = ops.equal_weights(["AAA", "BBB", "CCC", "DDD"])
        self.assertTrue(all(abs(w - 0.25) < 1e-12 for w in weights.values()))

    def test_inverse_volatility_weights_favour_calm_asset(self):
        weights = ops.inverse_volatility_weights(ASSET_RETURNS)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertGreater(weights["BBB"], weights["AAA"])

    def test_expected_portfolio_return(self):
        result = ops.expected_portfolio_return(
            {"AAA": 0.5, "BBB": 0.5}, {"AAA": 0.10, "BBB": 0.04})
        self.assertAlmostEqual(result, 0.07)

    def test_covariance_length_mismatch_raises(self):
        with self.assertRaises(ValidationError):
            ops.covariance_matrix({"AAA": [0.01, 0.02], "BBB": [0.01]})


class TestDiversification(unittest.TestCase):
    def test_herfindahl_equal_weights(self):
        self.assertAlmostEqual(
            div.herfindahl_index({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}),
            0.25)

    def test_effective_positions(self):
        self.assertAlmostEqual(
            div.effective_number_of_positions({"A": 0.5, "B": 0.5}), 2.0)
        self.assertAlmostEqual(
            div.effective_number_of_positions({"A": 1.0}), 1.0)

    def test_concentration_ratio(self):
        weights = {"A": 0.5, "B": 0.3, "C": 0.2}
        self.assertAlmostEqual(div.concentration_ratio(weights, 2), 0.8)

    def test_largest_position(self):
        self.assertEqual(div.largest_position({"A": 0.2, "B": 0.8}), ("B", 0.8))

    def test_entropy_max_for_equal_weights(self):
        self.assertAlmostEqual(
            div.normalized_entropy({"A": 0.5, "B": 0.5}), 1.0)
        self.assertEqual(div.normalized_entropy({"A": 1.0}), 0.0)

    def test_diversification_score_ordering(self):
        equal = div.diversification_score({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
        concentrated = div.diversification_score({"A": 0.97, "B": 0.01, "C": 0.01, "D": 0.01})
        self.assertGreater(equal, concentrated)
        self.assertAlmostEqual(equal, 100.0)

    def test_group_concentration(self):
        self.assertEqual(
            div.group_concentration({"Tech": 0.6, "Bonds": 0.4}, 0.45), ["Tech"])

    def test_report(self):
        report = div.diversification_report({"A": 0.6, "B": 0.4})
        self.assertEqual(report["positions"], 2)
        self.assertEqual(report["top1_ticker"], "A")


if __name__ == "__main__":
    unittest.main()
