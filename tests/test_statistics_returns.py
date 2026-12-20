import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finance_risk_platform import returns as ret
from finance_risk_platform import statistics as stats
from finance_risk_platform.errors import ValidationError


class TestStatistics(unittest.TestCase):
    def test_mean_median(self):
        self.assertEqual(stats.mean([1, 2, 3, 4]), 2.5)
        self.assertEqual(stats.median([1, 2, 3, 4]), 2.5)

    def test_variance_sample_vs_population(self):
        self.assertAlmostEqual(stats.variance([2, 4, 6]), 4.0)
        self.assertAlmostEqual(stats.variance([2, 4, 6], sample=False), 8 / 3)

    def test_stdev(self):
        self.assertAlmostEqual(stats.stdev([2, 4, 6]), 2.0)

    def test_covariance_and_correlation_perfect(self):
        self.assertAlmostEqual(stats.correlation([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(stats.correlation([1, 2, 3], [6, 4, 2]), -1.0)

    def test_correlation_constant_series_raises(self):
        with self.assertRaises(ValidationError):
            stats.correlation([1, 1, 1], [1, 2, 3])

    def test_percentile_interpolation(self):
        self.assertAlmostEqual(stats.percentile([0, 10], 0.25), 2.5)
        self.assertEqual(stats.percentile([5], 0.9), 5)

    def test_normal_ppf_known_values(self):
        self.assertAlmostEqual(stats.normal_ppf(0.5), 0.0, places=9)
        self.assertAlmostEqual(stats.normal_ppf(0.975), 1.959964, places=5)
        self.assertAlmostEqual(stats.normal_ppf(0.95), 1.644854, places=5)

    def test_normal_cdf_ppf_round_trip(self):
        self.assertAlmostEqual(stats.normal_cdf(stats.normal_ppf(0.9)), 0.9, places=9)

    def test_skewness_symmetric_is_zero(self):
        self.assertAlmostEqual(stats.skewness([1, 2, 3, 4, 5]), 0.0, places=9)

    def test_summary_keys(self):
        summary = stats.summary([0.01, -0.02, 0.03, 0.0])
        self.assertEqual(summary["count"], 4)
        self.assertIn("p95", summary)


class TestReturns(unittest.TestCase):
    def test_simple_returns(self):
        result = ret.simple_returns([100, 110, 99])
        self.assertAlmostEqual(result[0], 0.1)
        self.assertAlmostEqual(result[1], -0.1)

    def test_log_returns(self):
        result = ret.log_returns([100, 110])
        self.assertAlmostEqual(result[0], math.log(1.1))

    def test_prices_must_be_positive(self):
        with self.assertRaises(ValidationError):
            ret.simple_returns([100, 0])

    def test_cumulative_return(self):
        self.assertAlmostEqual(ret.cumulative_return([0.1, -0.1]), -0.01)

    def test_wealth_index(self):
        result = ret.wealth_index([0.1, -0.1], 100)
        for got, want in zip(result, [100.0, 110.0, 99.0]):
            self.assertAlmostEqual(got, want)

    def test_annualized_return_one_year(self):
        daily = [0.001] * 252
        self.assertAlmostEqual(ret.annualized_return(daily), 1.001 ** 252 - 1)

    def test_rolling_returns(self):
        result = ret.rolling_returns([0.1, 0.1, 0.1], 2)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0], 0.21)

    def test_portfolio_returns_weighted(self):
        result = ret.portfolio_returns(
            {"AAA": 0.6, "BBB": 0.4},
            {"AAA": [0.10, 0.0], "BBB": [0.0, 0.05]})
        self.assertAlmostEqual(result[0], 0.06)
        self.assertAlmostEqual(result[1], 0.02)

    def test_log_simple_conversion_round_trip(self):
        simple = [0.05, -0.03, 0.0]
        back = ret.convert_log_to_simple(ret.convert_simple_to_log(simple))
        for a, b in zip(simple, back):
            self.assertAlmostEqual(a, b)

    def test_excess_returns(self):
        result = ret.excess_returns([0.01], 0.0)
        self.assertAlmostEqual(result[0], 0.01)


if __name__ == "__main__":
    unittest.main()
