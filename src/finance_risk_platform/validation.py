"""Input validation helpers shared by every subsystem.

All validators raise :class:`ValidationError` with a precise message and
return the cleaned value, so callers can use them inline.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Mapping, Sequence

from .errors import ValidationError

_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,14}$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def require_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{name} must be finite, got {value!r}")
    return result


def require_positive(value: float, name: str) -> float:
    result = require_finite(value, name)
    if result <= 0:
        raise ValidationError(f"{name} must be positive, got {result}")
    return result


def require_non_negative(value: float, name: str) -> float:
    result = require_finite(value, name)
    if result < 0:
        raise ValidationError(f"{name} must be non-negative, got {result}")
    return result


def require_probability(value: float, name: str = "confidence") -> float:
    result = require_finite(value, name)
    if not 0.0 < result < 1.0:
        raise ValidationError(f"{name} must be in (0, 1), got {result}")
    return result


def validate_ticker(ticker: str) -> str:
    if not isinstance(ticker, str):
        raise ValidationError("ticker must be a string")
    cleaned = ticker.strip().upper()
    if not _TICKER_RE.match(cleaned):
        raise ValidationError(f"invalid ticker: {ticker!r}")
    return cleaned


def validate_currency(code: str) -> str:
    if not isinstance(code, str):
        raise ValidationError("currency must be a string")
    cleaned = code.strip().upper()
    if not _CURRENCY_RE.match(cleaned):
        raise ValidationError(f"invalid ISO-4217 currency code: {code!r}")
    return cleaned


def validate_non_empty_text(value: str, name: str, max_length: int = 200) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be non-empty text")
    cleaned = value.strip()
    if len(cleaned) > max_length:
        raise ValidationError(f"{name} exceeds {max_length} characters")
    return cleaned


def validate_series(values: Sequence[float], name: str = "series",
                    min_length: int = 1) -> list[float]:
    if values is None:
        raise ValidationError(f"{name} must not be None")
    cleaned = [require_finite(v, f"{name}[{i}]") for i, v in enumerate(values)]
    if len(cleaned) < min_length:
        raise ValidationError(
            f"{name} needs at least {min_length} observation(s), got {len(cleaned)}")
    return cleaned


def validate_prices(values: Sequence[float], name: str = "prices") -> list[float]:
    cleaned = validate_series(values, name, min_length=1)
    for i, v in enumerate(cleaned):
        if v <= 0:
            raise ValidationError(f"{name}[{i}] must be positive, got {v}")
    return cleaned


def validate_weights(weights: Mapping[str, float], *, allow_short: bool = False,
                     tolerance: float = 1e-6) -> dict[str, float]:
    if not weights:
        raise ValidationError("weights must not be empty")
    cleaned: dict[str, float] = {}
    for key, value in weights.items():
        ticker = validate_ticker(str(key))
        w = require_finite(value, f"weight[{ticker}]")
        if not allow_short and w < 0:
            raise ValidationError(f"weight[{ticker}] must be non-negative, got {w}")
        cleaned[ticker] = w
    total = sum(cleaned.values())
    if abs(total - 1.0) > tolerance:
        raise ValidationError(f"weights must sum to 1.0, got {total:.10f}")
    return cleaned


def normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    if not weights:
        raise ValidationError("weights must not be empty")
    cleaned = {validate_ticker(str(k)): require_non_negative(v, f"weight[{k}]")
               for k, v in weights.items()}
    total = sum(cleaned.values())
    if total <= 0:
        raise ValidationError("weights must have a positive total")
    return {k: v / total for k, v in cleaned.items()}


def validate_same_length(*series: Iterable, names: Sequence[str] | None = None) -> int:
    lengths = [len(list(s)) for s in series]
    if len(set(lengths)) > 1:
        label = ", ".join(names) if names else "series"
        raise ValidationError(f"length mismatch among {label}: {lengths}")
    return lengths[0] if lengths else 0
