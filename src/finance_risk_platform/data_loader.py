"""CSV/JSON ingestion for price histories and return series.

Supported CSV layouts
---------------------
Wide:  ``date,AAA,BBB`` one column per ticker.
Long:  ``date,ticker,close`` one row per observation.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Mapping

from .errors import ValidationError
from .validation import validate_prices, validate_ticker


def parse_wide_price_csv(text: str) -> dict[str, list[float]]:
    rows = [row for row in csv.reader(io.StringIO(text)) if row]
    if len(rows) < 2:
        raise ValidationError("price CSV needs a header and at least one data row")
    header = [h.strip() for h in rows[0]]
    if len(header) < 2:
        raise ValidationError("wide price CSV needs date plus >=1 ticker column")
    tickers = [validate_ticker(h) for h in header[1:]]
    series: dict[str, list[float]] = {t: [] for t in tickers}
    for line_no, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise ValidationError(
                f"line {line_no}: expected {len(header)} fields, got {len(row)}")
        for ticker, cell in zip(tickers, row[1:]):
            try:
                series[ticker].append(float(cell))
            except ValueError as exc:
                raise ValidationError(
                    f"line {line_no}: non-numeric price {cell!r}") from exc
    return {t: validate_prices(v, f"prices[{t}]") for t, v in series.items()}


def parse_long_price_csv(text: str) -> dict[str, list[float]]:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValidationError("long price CSV is missing a header")
    fields = {f.strip().lower(): f for f in reader.fieldnames}
    for required in ("ticker", "close"):
        if required not in fields:
            raise ValidationError(f"long price CSV needs a {required!r} column")
    dated: dict[str, list[tuple[str, float]]] = {}
    for line_no, row in enumerate(reader, start=2):
        ticker = validate_ticker(row[fields["ticker"]])
        try:
            price = float(row[fields["close"]])
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"line {line_no}: bad close price") from exc
        day = row[fields["date"]] if "date" in fields else ""
        dated.setdefault(ticker, []).append((str(day), price))
    if not dated:
        raise ValidationError("long price CSV contains no data rows")
    result = {}
    for ticker, observations in dated.items():
        observations.sort(key=lambda item: item[0])
        result[ticker] = validate_prices([p for _, p in observations],
                                         f"prices[{ticker}]")
    return result


def load_price_csv(path: str | Path) -> dict[str, list[float]]:
    text = Path(path).read_text(encoding="utf-8")
    first_line = text.splitlines()[0].lower() if text.strip() else ""
    if "ticker" in first_line and "close" in first_line:
        return parse_long_price_csv(text)
    return parse_wide_price_csv(text)


def load_returns_json(path: str | Path) -> dict[str, list[float]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError("returns JSON must map ticker -> list of returns")
    result: dict[str, list[float]] = {}
    for ticker, values in data.items():
        if not isinstance(values, list):
            raise ValidationError(f"returns[{ticker}] must be a list")
        result[validate_ticker(ticker)] = [float(v) for v in values]
    return result


def align_series(series: Mapping[str, list[float]]) -> dict[str, list[float]]:
    """Trim every series to the shortest length (most recent observations)."""
    if not series:
        raise ValidationError("series must not be empty")
    shortest = min(len(v) for v in series.values())
    if shortest == 0:
        raise ValidationError("cannot align an empty series")
    return {t: list(v[-shortest:]) for t, v in series.items()}


def prices_to_returns(prices: Mapping[str, list[float]]) -> dict[str, list[float]]:
    from .returns import simple_returns
    return {validate_ticker(t): simple_returns(v) for t, v in prices.items()}
