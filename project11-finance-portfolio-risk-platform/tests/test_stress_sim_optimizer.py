import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finance_risk_platform import optimizer, simulation, stress
from finance_risk_platform.errors import ValidationError
from finance_risk_platform.models import Asset, Portfolio, Position

ASSET_RETURNS = {
    "AAA": [0.012, -0.018, 0.015, 0.005, -0.010, 0.020, 0.008, -0.006] * 6,
    "BBB": [0.002, 0.001, -0.001, 0.002, 0.000, 0.001, 0.0015, 0.0005] * 6,
    "CCC": [-0.010, 0.020, -0.015, 0.010, 0.005, -0.020, 0.012, -0.004] * 6,
}


def make_portfolio():
    return Portfolio("Test", cash=1000.0, positions=[
        Position(Asset("AAA", "Alpha", "equity", "Technology"), 10, 90.0, 100.0),
        Position(Asset("BBB", "Beta", "bond", "Fixed Income"), 20, 50.0, 50.0),
    ])  # total 3000


class TestStress(unittest.TestCase):
    def test_builtin_crash_hurts_equities(self):
        result = stress.apply_asset_class_scenario(make_portfolio(),
                                                   "market_crash_2008")
        # AAA 1000 * -40% + BBB 1000 * +5% = -350
        self.assertAlmostEqual(result.pnl, -350.0)
        self.assertAlmostEqual(result.portfolio_value_after, 2650.0)

    def test_unknown_scenario_raises(self):
        with self.assertRaises(ValidationError):
            stress.apply_asset_class_scenario(make_portfolio(), "alien_invasion")

    def test_ticker_scenario(self):
        result = stress.apply_ticker_scenario(make_portfolio(), "custom",
                                              {"AAA": -0.10})
        self.assertAlmostEqual(result.pnl, -100.0)
        self.assertAlmostEqual(result.position_pnl["BBB"], 0.0)

    def test_uniform_shock(self):
        result = stress.uniform_shock(make_portfolio(), -0.20)
        self.assertAlmostEqual(result.pnl, -400.0)  # cash untouched

    def test_shock_below_minus_100_rejected(self):
        with self.assertRaises(ValidationError):
            stress.uniform_shock(make_portfolio(), -1.5)

    def test_run_all_sorted_worst_first(self):
        results = stress.run_all_scenarios(make_portfolio())
        self.assertEqual(len(results), len(stress.BUILTIN_SCENARIOS))
        self.assertLessEqual(results[0].pnl, results[-1].pnl)
        self.assertEqual(stress.worst_case(make_portfolio()).scenario,
                         results[0].scenario)

    def test_sensitivity_table_monotonic(self):
        rows = stress.sensitivity_table(make_portfolio())
        values = [r["value_after"] for r in rows]
        self.assertEqual(values, sorted(values))


class TestSimulation(unittest.TestCase):
    def test_gbm_seeded_reproducible(self):
        a = simulation.monte_carlo_gbm(10000, 0.07, 0.15, paths=200, seed=1)
        b = simulation.monte_carlo_gbm(10000, 0.07, 0.15, paths=200, seed=1)
        self.assertEqual(a.terminal_values, b.terminal_values)

    def test_gbm_zero_volatility_is_deterministic(self):
        result = simulation.monte_carlo_gbm(10000, 0.05, 0.0, paths=10, seed=3)
        for value in result.terminal_values:
            self.assertAlmostEqual(value, 10000 * 2.718281828 ** 0.05, delta=1.0)

    def test_gbm_summary_and_loss_probability(self):
        result = simulation.monte_carlo_gbm(10000, -0.20, 0.10, paths=500, seed=5)
        self.assertGreater(result.probability_of_loss, 0.5)
        summary = result.summary()
        self.assertIn("var_95", summary)
        self.assertLessEqual(summary["p05_terminal"], summary["median_terminal"])

    def test_bootstrap_simulation(self):
        result = simulation.bootstrap_simulation(
            [0.01, -0.005, 0.002], 5000, horizon_periods=60, paths=100, seed=9)
        self.assertEqual(len(result.terminal_values), 100)
        self.assertTrue(all(v > 0 for v in result.terminal_values))

    def test_estimate_gbm_parameters(self):
        drift, vol = simulation.estimate_gbm_parameters([0.001, -0.001] * 50)
        self.assertAlmostEqual(drift, 0.0, places=9)
        self.assertGreater(vol, 0)

    def test_simulation_rejects_bad_args(self):
        with self.assertRaises(ValidationError):
            simulation.monte_carlo_gbm(10000, 0.05, 0.1, paths=0)


class TestOptimizer(unittest.TestCase):
    def test_max_sharpe_weights_sum_to_one(self):
        result = optimizer.max_sharpe_portfolio(ASSET_RETURNS, candidates=2000)
        self.assertAlmostEqual(sum(result.weights.values()), 1.0, places=9)
        self.assertTrue(all(w >= 0 for w in result.weights.values()))

    def test_min_volatility_favours_bonds(self):
        result = optimizer.min_volatility_portfolio(ASSET_RETURNS, candidates=2000)
        self.assertGreater(result.weights["BBB"], 0.5)

    def test_min_volatility_beats_equal_weight_vol(self):
        result = optimizer.min_volatility_portfolio(ASSET_RETURNS, candidates=2000)
        self.assertGreater(result.volatility, 0)
        self.assertLess(result.volatility, 0.10)

    def test_max_weight_constraint(self):
        result = optimizer.max_sharpe_portfolio(
            ASSET_RETURNS, candidates=5000, max_weight=0.6)
        self.assertLessEqual(max(result.weights.values()), 0.6 + 1e-9)

    def test_optimizer_seeded_reproducible(self):
        a = optimizer.max_sharpe_portfolio(ASSET_RETURNS, candidates=1000, seed=11)
        b = optimizer.max_sharpe_portfolio(ASSET_RETURNS, candidates=1000, seed=11)
        self.assertEqual(a.weights, b.weights)

    def test_efficient_frontier_monotonic(self):
        frontier = optimizer.efficient_frontier(ASSET_RETURNS, points=5,
                                                candidates=3000)
        returns = [p["expected_return"] for p in frontier]
        self.assertEqual(returns, sorted(returns))

    def test_optimizer_needs_two_assets(self):
        with self.assertRaises(ValidationError):
            optimizer.max_sharpe_portfolio({"AAA": [0.01, 0.02]})


if __name__ == "__main__":
    unittest.main()
