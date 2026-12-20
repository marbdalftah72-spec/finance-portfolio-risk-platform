import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finance_risk_platform import risk
from finance_risk_platform.errors import ValidationError

RETURNS = [0.01, -0.02, 0.015, -0.005, 0.02, -0.01, 0.008, -0.03, 0.012, 0.004]


class TestRisk(unittest.TestCase):
    def test_volatility_annualises(self):
        daily = [0.01, -0.01] * 50
        vol = risk.volatility(daily)
        self.assertGreater(vol, 0.10)
        self.assertLess(vol, 0.20)

    def test_sharpe_positive_for_positive_drift(self):
        self.assertGreater(risk.sharpe_ratio([0.002, 0.001, 0.003, 0.0015] * 20), 0)

    def test_sortino_ignores_upside(self):
        series = [0.05, -0.001, 0.04, -0.001, 0.03, -0.002]
        self.assertGreater(risk.sortino_ratio(series), risk.sharpe_ratio(series))

    def test_beta_of_market_against_itself_is_one(self):
        self.assertAlmostEqual(risk.beta(RETURNS, RETURNS), 1.0)

    def test_beta_double_market_is_two(self):
        doubled = [2 * r for r in RETURNS]
        self.assertAlmostEqual(risk.beta(doubled, RETURNS), 2.0)

    def test_alpha_zero_for_market_itself(self):
        self.assertAlmostEqual(risk.alpha(RETURNS, RETURNS, 0.02), 0.0, places=9)

    def test_historical_var(self):
        series = [-0.10] * 10 + [0.01] * 90  # worst decile is -10%
        self.assertAlmostEqual(risk.historical_var(series, 0.95), 0.10, places=6)
        self.assertAlmostEqual(
            risk.historical_var(series, 0.95, portfolio_value=10000), 1000.0, places=4)

    def test_parametric_var_positive(self):
        self.assertGreater(risk.parametric_var(RETURNS, 0.95), 0)

    def test_cvar_at_least_var(self):
        self.assertGreaterEqual(risk.conditional_var(RETURNS, 0.95),
                                risk.historical_var(RETURNS, 0.95) - 1e-12)

    def test_var_confidence_validated(self):
        with self.assertRaises(ValidationError):
            risk.historical_var(RETURNS, 1.5)

    def test_max_drawdown_known_path(self):
        # 100 -> 120 -> 90 -> 120 : drawdown 25%, then recovers.
        series = [0.20, -0.25, 1 / 3]
        dd = risk.max_drawdown(series)
        self.assertAlmostEqual(dd.depth, 0.25)
        self.assertEqual(dd.peak_index, 1)
        self.assertEqual(dd.trough_index, 2)
        self.assertEqual(dd.recovery_index, 3)

    def test_max_drawdown_monotonic_up_is_zero(self):
        self.assertEqual(risk.max_drawdown([0.01, 0.02, 0.03]).depth, 0.0)

    def test_drawdown_series_non_positive(self):
        self.assertTrue(all(d <= 0 for d in risk.drawdown_series(RETURNS)))

    def test_tracking_error_zero_for_identical(self):
        self.assertAlmostEqual(risk.tracking_error(RETURNS, RETURNS), 0.0)

    def test_downside_deviation(self):
        self.assertEqual(risk.downside_deviation([0.01, 0.02]), 0.0)
        self.assertGreater(risk.downside_deviation(RETURNS), 0)

    def test_risk_report_complete(self):
        report = risk.risk_report(RETURNS, risk_free_rate=0.02)
        for key in ("volatility", "sharpe_ratio", "sortino_ratio",
                    "max_drawdown", "var_95", "cvar_95", "annualized_return"):
            self.assertIn(key, report)
        self.assertEqual(report["observations"], len(RETURNS))

    def test_ulcer_index(self):
        self.assertGreaterEqual(risk.ulcer_index(RETURNS), 0)
        self.assertEqual(risk.ulcer_index([0.01, 0.01]), 0.0)

    def test_calmar_ratio(self):
        series = [0.02, -0.05, 0.03, 0.02] * 10
        self.assertTrue(math.isfinite(risk.calmar_ratio(series)))


if __name__ == "__main__":
    unittest.main()
