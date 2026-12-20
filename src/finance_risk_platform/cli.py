"""Command-line interface.

Examples
--------
    python -m finance_risk_platform demo
    python -m finance_risk_platform analyze --format markdown
    python -m finance_risk_platform stress --scenario market_crash_2008
    python -m finance_risk_platform optimize --objective min_volatility
    python -m finance_risk_platform simulate --years 3 --paths 5000
    python -m finance_risk_platform rebalance --equal-weight
    python -m finance_risk_platform export-demo --out portfolio.json
    python -m finance_risk_platform analyze --portfolio portfolio.json
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .api import FinanceRiskAPI
from .errors import FinanceRiskError
from .reporting import format_money, format_pct
from .stress import BUILTIN_SCENARIOS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finance-risk",
        description="Finance Portfolio Risk Platform: portfolio analytics, "
                    "risk metrics, stress tests, optimisation and simulation.")
    parser.add_argument("--version", action="version",
                        version=f"finance-risk {__version__}")
    parser.add_argument("--portfolio", help="portfolio JSON file to load "
                        "(default: built-in demo portfolio)")
    parser.add_argument("--prices", help="price history CSV (wide or long)")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("demo", help="print the demo portfolio report")
    analyze = sub.add_parser("analyze", help="full analysis report")
    analyze.add_argument("--format", choices=["text", "markdown", "json", "csv"],
                         default="text")
    analyze.add_argument("--out", help="write report to this file instead of stdout")

    sub.add_parser("risk", help="risk metrics as JSON")
    sub.add_parser("alerts", help="risk alerts")
    sub.add_parser("benchmark", help="benchmark-relative metrics as JSON")
    sub.add_parser("attribution", help="return/risk attribution table")

    stress_cmd = sub.add_parser("stress", help="stress-test scenarios")
    stress_cmd.add_argument("--scenario", choices=sorted(BUILTIN_SCENARIOS),
                            help="run a single named scenario")

    opt = sub.add_parser("optimize", help="optimise portfolio weights")
    opt.add_argument("--objective", choices=["max_sharpe", "min_volatility"],
                     default="max_sharpe")
    opt.add_argument("--candidates", type=int, default=5000)

    sim = sub.add_parser("simulate", help="Monte Carlo simulation")
    sim.add_argument("--years", type=float, default=1.0)
    sim.add_argument("--paths", type=int, default=2000)

    reb = sub.add_parser("rebalance", help="rebalancing trade plan")
    reb.add_argument("--equal-weight", action="store_true",
                     help="target equal weights across held positions")
    reb.add_argument("--target", help="JSON object of ticker -> target weight")

    exp = sub.add_parser("export-demo", help="write the demo portfolio to JSON")
    exp.add_argument("--out", default="demo_portfolio.json")

    conv = sub.add_parser("convert", help="portfolio value in another currency")
    conv.add_argument("--currency", default="EUR")
    return parser


def _load_api(args: argparse.Namespace) -> FinanceRiskAPI:
    api = FinanceRiskAPI()
    if args.portfolio:
        api.load_portfolio_file(args.portfolio)
        from .demo import demo_price_history
        api.set_price_history(demo_price_history())
    else:
        api.load_demo()
    if args.prices:
        api.load_prices_csv(args.prices)
    return api


def _print_json(payload) -> None:
    print(json.dumps(payload, indent=2, default=str))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "demo"
    try:
        api = _load_api(args)
        if command == "demo":
            print(api.full_report("text"), end="")
        elif command == "analyze":
            report = api.full_report(args.format)
            if args.out:
                from pathlib import Path
                Path(args.out).write_text(report, encoding="utf-8")
                print(f"Report written to {args.out}")
            else:
                print(report, end="" if report.endswith("\n") else "\n")
        elif command == "risk":
            _print_json(api.risk_metrics())
        elif command == "alerts":
            for alert in api.alerts():
                print(f"[{alert['level'].upper()}] {alert['code']}: "
                      f"{alert['message']}")
        elif command == "benchmark":
            _print_json(api.benchmark_metrics())
        elif command == "attribution":
            for row in api.attribution_metrics():
                print(f"{row['ticker']:<8} weight {format_pct(row['weight']):>7}  "
                      f"risk share {format_pct(row['risk_contribution_pct']):>7}  "
                      f"avg contribution {row['avg_period_contribution']:+.6f}")
        elif command == "stress":
            if args.scenario:
                _print_json(api.stress_scenario(args.scenario))
            else:
                for result in api.stress_tests():
                    print(f"{result['scenario']:<20} P&L "
                          f"{format_money(result['pnl']):>16} "
                          f"({format_pct(result['pnl_pct'])})  value after "
                          f"{format_money(result['portfolio_value_after'])}")
        elif command == "optimize":
            _print_json(api.optimize(args.objective, args.candidates))
        elif command == "simulate":
            _print_json(api.monte_carlo(args.years, args.paths))
        elif command == "rebalance":
            if args.target:
                plan = api.rebalance_plan(json.loads(args.target))
            else:
                plan = api.equal_weight_plan()
            if not plan:
                print("Portfolio already matches the target; no trades needed.")
            for trade in plan:
                qty = (f" ({trade['quantity']:.4f} units)"
                       if trade["quantity"] is not None else "")
                print(f"{trade['side'].upper():<4} {trade['ticker']:<8} "
                      f"{format_money(trade['value'])}{qty}")
        elif command == "export-demo":
            _print_json(api.save_portfolio_file(args.out))
        elif command == "convert":
            _print_json(api.value_in_currency(args.currency))
        else:  # pragma: no cover - argparse restricts choices
            parser.print_help()
            return 2
    except FinanceRiskError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
