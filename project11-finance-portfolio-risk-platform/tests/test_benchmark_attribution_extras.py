import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finance_risk_platform import alerts as alerts_mod
from finance_risk_platform import attribution, benchmark, data_loader, liquidity
from finance_risk_platform.currency import CurrencyConverter
from finance_risk_platform.errors import ValidationError
from finance_risk_platform.models import Asset, Portfolio, Position

BENCH = [0.01, -0.02, 0.015, -0.005, 0.02, -0.01, 0.008, -0.03]
ASSET_RETURNS = {
    "AAA": [0.012, -0.018, 0.015, 0.005, -0.010, 0.020, 0.008, -0.006],
    "BBB": [0.002, 0.001, -0.001, 0.002, 0.000, 0.001, 0.0015, 0.0005],
}


def make_portfolio():
    return Portfolio("Test", cash=500.0, positions=[
        Position(Asset("AAA", "Alpha", "equity", "Technology", "USD"),
                 10, 90.0, 100.0),
        Position(Asset("BBB", "Beta", "bond", "Fixed Income", "EUR"),
                 20, 50.0, 50.0),
    ])


class TestBenchmark(unittest.TestCase):
    def test_capture_of_benchmark_itself_is_one(self):
        self.assertAlmostEqual(benchmark.up_capture(BENCH, BENCH), 1.0)
        self.assertAlmostEqual(benchmark.down_capture(BENCH, BENCH), 1.0)

    def test_batting_average(self):
        better = [r + 0.001 for r in BENCH]
        self.assertEqual(benchmark.batting_average(better, BENCH), 1.0)

    def test_active_return_sign(self):
        better = [r + 0.001 for r in BENCH]
        self.assertGreater(benchmark.active_return(better, BENCH), 0)

    def test_benchmark_report_keys(self):
        report = benchmark.benchmark_report([r * 1.1 for r in BENCH], BENCH)
        for key in ("beta", "alpha", "tracking_error", "information_ratio",
                    "up_capture", "down_capture"):
            self.assertIn(key, report)
        self.assertAlmostEqual(report["beta"], 1.1)


class TestAttribution(unittest.TestCase):
    def test_contribution_to_return_sums(self):
        contrib = attribution.contribution_to_return(
            {"AAA": 0.6, "BBB": 0.4}, {"AAA": 0.10, "BBB": 0.05})
        self.assertAlmostEqual(sum(contrib.values()), 0.08)

    def test_component_risk_sums_to_volatility(self):
        from finance_risk_platform.portfolio_ops import (
            covariance_matrix, portfolio_volatility)
        weights = {"AAA": 0.6, "BBB": 0.4}
        components = attribution.component_risk_contributions(weights, ASSET_RETURNS)
        tickers, cov = covariance_matrix(ASSET_RETURNS, annualize=252)
        vol = portfolio_volatility([weights[t] for t in tickers], cov)
        self.assertAlmostEqual(sum(components.values()), vol, places=9)

    def test_percentage_risk_sums_to_one(self):
        pct = attribution.percentage_risk_contributions(
            {"AAA": 0.5, "BBB": 0.5}, ASSET_RETURNS)
        self.assertAlmostEqual(sum(pct.values()), 1.0)
        self.assertGreater(pct["AAA"], pct["BBB"])  # AAA is far more volatile

    def test_attribution_report_sorted_by_risk(self):
        rows = attribution.attribution_report({"AAA": 0.5, "BBB": 0.5},
                                              ASSET_RETURNS)
        self.assertEqual(rows[0]["ticker"], "AAA")


class TestCurrencyLiquidityAlerts(unittest.TestCase):
    def test_currency_conversion_round_trip(self):
        converter = CurrencyConverter({"USD": 1.0, "EUR": 0.5})
        self.assertEqual(converter.convert(100, "USD", "EUR"), 50.0)
        self.assertEqual(converter.convert(50, "EUR", "USD"), 100.0)

    def test_currency_unknown_raises(self):
        with self.assertRaises(ValidationError):
            CurrencyConverter().convert(1, "USD", "XXX")

    def test_portfolio_value_in_currency(self):
        converter = CurrencyConverter({"USD": 1.0, "EUR": 0.5})
        # cash 500 USD + AAA 1000 USD + BBB 1000 EUR(=2000 USD) = 3500 USD
        self.assertAlmostEqual(
            converter.portfolio_value_in(make_portfolio(), "USD"), 3500.0)
        exposure = converter.currency_exposure(make_portfolio())
        self.assertAlmostEqual(sum(exposure.values()), 1.0)

    def test_days_to_liquidate(self):
        self.assertAlmostEqual(liquidity.days_to_liquidate(1000, 1000, 0.2), 5.0)

    def test_liquidation_value_haircut(self):
        # cash 500 + invested 2000 * 0.98
        self.assertAlmostEqual(
            liquidity.liquidation_value(make_portfolio(), 0.02), 2460.0)

    def test_illiquid_weight(self):
        weight = liquidity.illiquid_weight(
            make_portfolio(), {"AAA": 100000, "BBB": 10}, max_days=5)
        self.assertAlmostEqual(weight, 0.5)

    def test_alerts_flag_concentration(self):
        concentrated = Portfolio("C", cash=0.0, positions=[
            Position(Asset("AAA", "Alpha", "equity", "Technology"), 100, 90, 100),
            Position(Asset("BBB", "Beta", "bond", "Fixed Income"), 1, 50, 50),
        ])
        codes = {a.code for a in alerts_mod.evaluate_alerts(concentrated)}
        self.assertIn("single_position_concentration", codes)

    def test_alerts_all_clear_for_balanced(self):
        balanced = Portfolio("B", cash=100.0, positions=[
            Position(Asset(f"T{i}", f"Asset {i}", "equity", f"Sector{i}"),
                     10, 90, 100) for i in range(10)])
        alerts = alerts_mod.evaluate_alerts(balanced)
        self.assertEqual(alerts[0].code, "all_clear")


class TestDataLoader(unittest.TestCase):
    def test_parse_wide_csv(self):
        text = "date,AAA,BBB\n2026-01-01,100,50\n2026-01-02,101,51\n"
        result = data_loader.parse_wide_price_csv(text)
        self.assertEqual(result["AAA"], [100.0, 101.0])

    def test_parse_long_csv_sorted_by_date(self):
        text = ("date,ticker,close\n2026-01-02,AAA,101\n"
                "2026-01-01,AAA,100\n2026-01-01,BBB,50\n2026-01-02,BBB,51\n")
        result = data_loader.parse_long_price_csv(text)
        self.assertEqual(result["AAA"], [100.0, 101.0])

    def test_parse_csv_rejects_garbage(self):
        with self.assertRaises(ValidationError):
            data_loader.parse_wide_price_csv("date,AAA\n2026-01-01,banana\n")

    def test_align_series_trims_to_shortest(self):
        aligned = data_loader.align_series({"AAA": [1, 2, 3], "BBB": [4, 5]})
        self.assertEqual(aligned["AAA"], [2, 3])

    def test_prices_to_returns(self):
        result = data_loader.prices_to_returns({"AAA": [100.0, 110.0]})
        self.assertAlmostEqual(result["AAA"][0], 0.1)


if __name__ == "__main__":
    unittest.main()
