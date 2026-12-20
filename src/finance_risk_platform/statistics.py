"""Descriptive statistics implemented on the standard library only."""
from __future__ import annotations

import math
from typing import Sequence

from .errors import InsufficientDataError, ValidationError
from .validation import require_probability, validate_series


def mean(values: Sequence[float]) -> float:
    data = validate_series(values, "values")
    return sum(data) / len(data)


def variance(values: Sequence[float], *, sample: bool = True) -> float:
    data = validate_series(values, "values")
    if sample and len(data) < 2:
        raise InsufficientDataError("sample variance needs at least 2 observations")
    mu = sum(data) / len(data)
    denom = (len(data) - 1) if sample else len(data)
    return sum((x - mu) ** 2 for x in data) / denom


def stdev(values: Sequence[float], *, sample: bool = True) -> float:
    return math.sqrt(variance(values, sample=sample))


def covariance(xs: Sequence[float], ys: Sequence[float], *,
               sample: bool = True) -> float:
    x = validate_series(xs, "xs")
    y = validate_series(ys, "ys")
    if len(x) != len(y):
        raise ValidationError(f"length mismatch: {len(x)} vs {len(y)}")
    if sample and len(x) < 2:
        raise InsufficientDataError("sample covariance needs at least 2 observations")
    mx, my = sum(x) / len(x), sum(y) / len(y)
    denom = (len(x) - 1) if sample else len(x)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / denom


def correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    sx, sy = stdev(xs), stdev(ys)
    if sx == 0 or sy == 0:
        raise ValidationError("correlation undefined for a constant series")
    result = covariance(xs, ys) / (sx * sy)
    return max(-1.0, min(1.0, result))


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile; q in [0, 1]."""
    data = sorted(validate_series(values, "values"))
    if not 0.0 <= q <= 1.0:
        raise ValidationError(f"q must be in [0, 1], got {q}")
    if len(data) == 1:
        return data[0]
    rank = q * (len(data) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return data[int(rank)]
    frac = rank - low
    return data[low] * (1 - frac) + data[high] * frac


def median(values: Sequence[float]) -> float:
    return percentile(values, 0.5)


def skewness(values: Sequence[float]) -> float:
    data = validate_series(values, "values", min_length=3)
    mu, sigma = mean(data), stdev(data, sample=False)
    if sigma == 0:
        return 0.0
    n = len(data)
    return (n / ((n - 1) * (n - 2))) * sum(((x - mu) / sigma) ** 3 for x in data)


def excess_kurtosis(values: Sequence[float]) -> float:
    data = validate_series(values, "values", min_length=4)
    mu, sigma = mean(data), stdev(data, sample=False)
    if sigma == 0:
        return 0.0
    n = len(data)
    return (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))
            * sum(((x - mu) / sigma) ** 4 for x in data)
            - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def zscore(value: float, values: Sequence[float]) -> float:
    sigma = stdev(values)
    if sigma == 0:
        raise ValidationError("z-score undefined for a constant series")
    return (float(value) - mean(values)) / sigma


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_ppf(p: float) -> float:
    """Inverse normal CDF (Acklam's rational approximation, refined once)."""
    p = require_probability(p, "p")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285984469534e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    # One Halley refinement step for near machine precision.
    err = normal_cdf(x) - p
    pdf = math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    if pdf > 0:
        x -= err / pdf
    return x


def summary(values: Sequence[float]) -> dict[str, float]:
    data = validate_series(values, "values", min_length=2)
    return {
        "count": float(len(data)), "mean": mean(data), "median": median(data),
        "stdev": stdev(data), "variance": variance(data),
        "min": min(data), "max": max(data),
        "p05": percentile(data, 0.05), "p25": percentile(data, 0.25),
        "p75": percentile(data, 0.75), "p95": percentile(data, 0.95),
        "skewness": skewness(data) if len(data) >= 3 else 0.0,
    }
