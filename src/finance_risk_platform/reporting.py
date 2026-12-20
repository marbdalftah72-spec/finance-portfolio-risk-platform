"""Human-readable reporting: text, Markdown, JSON and CSV renderers."""
from __future__ import annotations

import csv
import io
import json
from typing import Any, Mapping, Sequence

from .diversification import diversification_report
from .models import Portfolio


def format_pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def format_money(value: float, currency: str = "USD") -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}{currency} {abs(value):,.2f}"


def portfolio_summary(portfolio: Portfolio) -> dict[str, Any]:
    weights = portfolio.weights(include_cash=False) \
        if portfolio.invested_value else {}
    # Rebase invested weights for diversification diagnostics.
    invested_weights = {p.ticker: p.market_value / portfolio.invested_value
                        for p in portfolio.positions} \
        if portfolio.invested_value else {}
    return {
        "name": portfolio.name,
        "base_currency": portfolio.base_currency,
        "cash": portfolio.cash,
        "invested_value": portfolio.invested_value,
        "total_value": portfolio.total_value,
        "unrealized_pnl": portfolio.unrealized_pnl,
        "positions": [
            {"ticker": p.ticker, "name": p.asset.name,
             "asset_class": p.asset.asset_class, "sector": p.asset.sector,
             "quantity": p.quantity, "current_price": p.current_price,
             "market_value": p.market_value,
             "weight": invested_weights.get(p.ticker, 0.0),
             "unrealized_pnl": p.unrealized_pnl,
             "unrealized_pnl_pct": p.unrealized_pnl_pct}
            for p in portfolio.positions
        ],
        "allocation_by_sector": portfolio.allocation_by("sector"),
        "allocation_by_asset_class": portfolio.allocation_by("asset_class"),
        "diversification": diversification_report(invested_weights)
        if invested_weights else {},
        "weights_including_cash": weights,
    }


def render_text_report(summary: Mapping[str, Any],
                       risk: Mapping[str, float] | None = None,
                       alerts: Sequence[Mapping[str, str]] | None = None) -> str:
    lines = [
        "=" * 64,
        f"Portfolio: {summary['name']}  ({summary['base_currency']})",
        "=" * 64,
        f"Total value     : {format_money(summary['total_value'], summary['base_currency'])}",
        f"Invested        : {format_money(summary['invested_value'], summary['base_currency'])}",
        f"Cash            : {format_money(summary['cash'], summary['base_currency'])}",
        f"Unrealized P&L  : {format_money(summary['unrealized_pnl'], summary['base_currency'])}",
        "",
        "Positions:",
    ]
    for pos in summary["positions"]:
        lines.append(
            f"  {pos['ticker']:<8} {pos['quantity']:>10.4f} @ "
            f"{pos['current_price']:>10.2f}  value "
            f"{format_money(pos['market_value'], summary['base_currency']):>16}  "
            f"weight {format_pct(pos['weight']):>7}  "
            f"P&L {format_pct(pos['unrealized_pnl_pct']):>8}")
    if summary.get("diversification"):
        div = summary["diversification"]
        lines += ["", "Diversification:",
                  f"  Effective positions : {div['effective_positions']:.2f} "
                  f"of {div['positions']}",
                  f"  Score (0-100)       : {div['score_0_100']:.1f}"]
    if risk:
        lines += ["", "Risk metrics:"]
        for key in ("annualized_return", "volatility", "sharpe_ratio",
                    "sortino_ratio", "max_drawdown", "var_95", "cvar_95"):
            if key in risk:
                value = risk[key]
                rendered = format_pct(value) if key not in (
                    "sharpe_ratio", "sortino_ratio") else f"{value:.3f}"
                lines.append(f"  {key:<22}: {rendered}")
    if alerts:
        lines += ["", "Alerts:"]
        for alert in alerts:
            lines.append(f"  [{alert['level'].upper()}] {alert['message']}")
    return "\n".join(lines) + "\n"


def render_markdown_report(summary: Mapping[str, Any],
                           risk: Mapping[str, float] | None = None) -> str:
    lines = [f"# Portfolio Report: {summary['name']}", "",
             f"- **Total value:** "
             f"{format_money(summary['total_value'], summary['base_currency'])}",
             f"- **Cash:** {format_money(summary['cash'], summary['base_currency'])}",
             f"- **Unrealized P&L:** "
             f"{format_money(summary['unrealized_pnl'], summary['base_currency'])}",
             "", "## Positions", "",
             "| Ticker | Sector | Quantity | Price | Value | Weight | P&L % |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for pos in summary["positions"]:
        lines.append(
            f"| {pos['ticker']} | {pos['sector']} | {pos['quantity']:.4f} | "
            f"{pos['current_price']:.2f} | {pos['market_value']:,.2f} | "
            f"{format_pct(pos['weight'])} | {format_pct(pos['unrealized_pnl_pct'])} |")
    if risk:
        lines += ["", "## Risk Metrics", "", "| Metric | Value |", "|---|---:|"]
        for key, value in risk.items():
            lines.append(f"| {key} | {value:.6f} |")
    return "\n".join(lines) + "\n"


def render_json_report(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, default=str) + "\n"


def positions_csv(summary: Mapping[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["ticker", "name", "asset_class", "sector", "quantity",
                     "current_price", "market_value", "weight",
                     "unrealized_pnl", "unrealized_pnl_pct"])
    for pos in summary["positions"]:
        writer.writerow([pos["ticker"], pos["name"], pos["asset_class"],
                         pos["sector"], pos["quantity"], pos["current_price"],
                         pos["market_value"], pos["weight"],
                         pos["unrealized_pnl"], pos["unrealized_pnl_pct"]])
    return buffer.getvalue()
