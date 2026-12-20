"""Platform configuration with validation and JSON round-tripping."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import ConfigurationError
from .validation import require_probability, validate_currency


@dataclass
class PlatformConfig:
    base_currency: str = "USD"
    risk_free_rate: float = 0.02
    periods_per_year: int = 252
    var_confidence: float = 0.95
    rebalance_tolerance: float = 0.05
    monte_carlo_paths: int = 2000
    monte_carlo_seed: int = 42

    def __post_init__(self) -> None:
        try:
            self.base_currency = validate_currency(self.base_currency)
            self.var_confidence = require_probability(self.var_confidence,
                                                      "var_confidence")
        except Exception as exc:  # normalise to ConfigurationError
            raise ConfigurationError(str(exc)) from exc
        if not -0.10 <= self.risk_free_rate <= 1.0:
            raise ConfigurationError("risk_free_rate must be in [-0.10, 1.0]")
        if self.periods_per_year <= 0:
            raise ConfigurationError("periods_per_year must be positive")
        if not 0 <= self.rebalance_tolerance < 1:
            raise ConfigurationError("rebalance_tolerance must be in [0, 1)")
        if self.monte_carlo_paths <= 0:
            raise ConfigurationError("monte_carlo_paths must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PlatformConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ConfigurationError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n",
                          encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "PlatformConfig":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"cannot load config {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigurationError("config file must contain a JSON object")
        return cls.from_dict(data)
