import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finance_risk_platform import FinanceRiskAPI, PlatformConfig
from finance_risk_platform.cli import main as cli_main
from finance_risk_platform.demo import demo_portfolio
from finance_risk_platform.errors import (ConfigurationError, PersistenceError,
                                          ValidationError)
from finance_risk_platform.persistence import load_portfolio, save_portfolio
from finance_risk_platform.reporting import (format_money, format_pct,
                                             portfolio_summary,
                                             render_markdown_report,
                                             render_text_report)


class TestPersistence(unittest.TestCase):
    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "portfolio.json"
            save_portfolio(demo_portfolio(), path)
            restored = load_portfolio(path)
            self.assertEqual(restored.name, demo_portfolio().name)
            self.assertAlmostEqual(restored.total_value,
                                   demo_portfolio().total_value)

    def test_load_missing_file_raises(self):
        with self.assertRaises(PersistenceError):
            load_portfolio("/nonexistent/portfolio.json")

    def test_load_corrupt_json_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(PersistenceError):
                load_portfolio(path)

    def test_load_wrong_schema_version_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v99.json"
            path.write_text(json.dumps(
                {"schema_version": 99, "kind": "portfolio", "data": {}}),
                encoding="utf-8")
            with self.assertRaises(PersistenceError):
                load_portfolio(path)


class TestConfig(unittest.TestCase):
    def test_config_defaults_and_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            PlatformConfig(risk_free_rate=0.03).save(path)
            loaded = PlatformConfig.load(path)
            self.assertEqual(loaded.risk_free_rate, 0.03)

    def test_config_rejects_unknown_keys(self):
        with self.assertRaises(ConfigurationError):
            PlatformConfig.from_dict({"surprise": 1})

    def test_config_rejects_bad_confidence(self):
        with self.assertRaises(ConfigurationError):
            PlatformConfig(var_confidence=1.5)


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.api = FinanceRiskAPI()
        self.api.load_demo()

    def test_summary_totals(self):
        summary = self.api.summary()
        self.assertGreater(summary["total_value"], summary["invested_value"])
        self.assertEqual(len(summary["positions"]), 6)

    def test_risk_metrics_from_demo_history(self):
        metrics = self.api.risk_metrics()
        self.assertGreater(metrics["volatility"], 0)
        self.assertGreater(metrics["observations"], 200)

    def test_benchmark_metrics(self):
        metrics = self.api.benchmark_metrics()
        self.assertIn("beta", metrics)

    def test_stress_and_sensitivity(self):
        results = self.api.stress_tests()
        self.assertEqual(len(results), 6)
        self.assertLess(results[0]["pnl"], 0)
        self.assertEqual(len(self.api.sensitivity()), 8)

    def test_optimize_and_monte_carlo(self):
        optimum = self.api.optimize("min_volatility", candidates=1500)
        self.assertAlmostEqual(sum(optimum["weights"].values()), 1.0, places=9)
        sim = self.api.monte_carlo(horizon_years=1.0, paths=300)
        self.assertIn("probability_of_loss", sim)

    def test_rebalance_equal_weight_plan(self):
        plan = self.api.equal_weight_plan()
        self.assertTrue(plan)
        self.assertTrue(all(t["side"] in ("buy", "sell") for t in plan))

    def test_alerts_and_attribution(self):
        self.assertTrue(self.api.alerts())
        rows = self.api.attribution_metrics()
        self.assertAlmostEqual(
            sum(r["risk_contribution_pct"] for r in rows), 1.0, places=9)

    def test_full_report_formats(self):
        self.assertIn("Demo Balanced Portfolio", self.api.full_report("text"))
        self.assertIn("# Portfolio Report", self.api.full_report("markdown"))
        payload = json.loads(self.api.full_report("json"))
        self.assertIn("risk", payload)
        self.assertTrue(self.api.full_report("csv").startswith("ticker,"))
        with self.assertRaises(ValidationError):
            self.api.full_report("pdf")

    def test_api_without_portfolio_raises(self):
        with self.assertRaises(ValidationError):
            FinanceRiskAPI().summary()

    def test_value_in_currency(self):
        result = self.api.value_in_currency("EUR")
        self.assertEqual(result["currency"], "EUR")
        self.assertGreater(result["total_value"], 0)


class TestReporting(unittest.TestCase):
    def test_format_helpers(self):
        self.assertEqual(format_pct(0.1234), "12.34%")
        self.assertEqual(format_money(1234.5, "USD"), "USD 1,234.50")
        self.assertEqual(format_money(-10, "EUR"), "-EUR 10.00")

    def test_text_and_markdown_reports(self):
        summary = portfolio_summary(demo_portfolio())
        self.assertIn("Positions:", render_text_report(summary))
        self.assertIn("| Ticker |", render_markdown_report(summary))


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_demo(self):
        code, out, _ = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("Demo Balanced Portfolio", out)

    def test_cli_risk_json(self):
        code, out, _ = self.run_cli(["risk"])
        self.assertEqual(code, 0)
        self.assertIn("volatility", json.loads(out))

    def test_cli_stress_single_scenario(self):
        code, out, _ = self.run_cli(["stress", "--scenario", "rate_shock"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["scenario"], "rate_shock")

    def test_cli_rebalance_equal_weight(self):
        code, out, _ = self.run_cli(["rebalance", "--equal-weight"])
        self.assertEqual(code, 0)
        self.assertTrue("BUY" in out or "SELL" in out)

    def test_cli_export_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "demo.json")
            code, _, _ = self.run_cli(["export-demo", "--out", path])
            self.assertEqual(code, 0)
            code, out, _ = self.run_cli(["--portfolio", path, "demo"])
            self.assertEqual(code, 0)
            self.assertIn("Demo Balanced Portfolio", out)

    def test_cli_simulate_and_optimize(self):
        code, out, _ = self.run_cli(["simulate", "--paths", "200"])
        self.assertEqual(code, 0)
        self.assertIn("mean_terminal", json.loads(out))
        code, out, _ = self.run_cli(
            ["optimize", "--objective", "min_volatility", "--candidates", "800"])
        self.assertEqual(code, 0)
        self.assertIn("weights", json.loads(out))

    def test_cli_bad_portfolio_file_errors_cleanly(self):
        code, _, err = self.run_cli(
            ["--portfolio", "/nonexistent/x.json", "demo"])
        self.assertEqual(code, 1)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
