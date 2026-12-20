"""Concentration and diversification diagnostics."""
from __future__ import annotations

import math
from typing import Mapping

from .errors import ValidationError
from .validation import normalize_weights


def herfindahl_index(weights: Mapping[str, float]) -> float:
    """HHI in [1/n, 1]; higher means more concentrated."""
    normalized = normalize_weights(weights)
    return sum(w * w for w in normalized.values())


def effective_number_of_positions(weights: Mapping[str, float]) -> float:
    hhi = herfindahl_index(weights)
    return 1.0 / hhi if hhi else 0.0


def concentration_ratio(weights: Mapping[str, float], top_n: int = 3) -> float:
    if top_n <= 0:
        raise ValidationError("top_n must be positive")
    normalized = normalize_weights(weights)
    ranked = sorted(normalized.values(), reverse=True)
    return sum(ranked[:top_n])


def largest_position(weights: Mapping[str, float]) -> tuple[str, float]:
    normalized = normalize_weights(weights)
    ticker = max(normalized, key=lambda t: normalized[t])
    return ticker, normalized[ticker]


def entropy(weights: Mapping[str, float]) -> float:
    normalized = normalize_weights(weights)
    return -sum(w * math.log(w) for w in normalized.values() if w > 0)


def normalized_entropy(weights: Mapping[str, float]) -> float:
    """Entropy scaled to [0, 1]; 1 means perfectly equal weights."""
    normalized = normalize_weights(weights)
    if len(normalized) <= 1:
        return 0.0
    return entropy(normalized) / math.log(len(normalized))


def diversification_score(weights: Mapping[str, float]) -> float:
    """0-100 heuristic blending effective positions and entropy."""
    normalized = normalize_weights(weights)
    n = len(normalized)
    if n == 0:
        return 0.0
    eff_ratio = effective_number_of_positions(normalized) / n
    return round(100.0 * (0.6 * eff_ratio + 0.4 * normalized_entropy(normalized)), 4)


def group_concentration(group_weights: Mapping[str, float],
                        threshold: float = 0.40) -> list[str]:
    """Groups whose weight exceeds the threshold (e.g. a sector cap)."""
    if not 0 < threshold <= 1:
        raise ValidationError("threshold must be in (0, 1]")
    return sorted(g for g, w in group_weights.items() if w > threshold)


def diversification_report(weights: Mapping[str, float]) -> dict:
    normalized = normalize_weights(weights)
    ticker, weight = largest_position(normalized)
    return {
        "positions": len(normalized),
        "herfindahl_index": herfindahl_index(normalized),
        "effective_positions": effective_number_of_positions(normalized),
        "top1_weight": weight,
        "top1_ticker": ticker,
        "top3_weight": concentration_ratio(normalized, 3),
        "entropy": entropy(normalized),
        "normalized_entropy": normalized_entropy(normalized),
        "score_0_100": diversification_score(normalized),
    }
