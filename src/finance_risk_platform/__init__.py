"""Finance Portfolio Risk Platform.

A dependency-free (Python standard library only) platform for portfolio
analytics: positions and transactions, return/risk statistics, VaR and
expected shortfall, diversification and concentration diagnostics, stress
testing, Monte Carlo simulation, long-only optimisation, attribution,
benchmark analysis, liquidity, currency conversion, alerts, reporting
(text/Markdown/JSON/CSV), JSON persistence, an API-like facade and a CLI.
"""
from .api import FinanceRiskAPI
from .config import PlatformConfig
from .errors import (ConfigurationError, FinanceRiskError,
                     InsufficientDataError, PersistenceError, ValidationError)
from .models import Asset, Portfolio, Position, Transaction

__version__ = "1.0.0"

__all__ = [
    "FinanceRiskAPI", "PlatformConfig", "Asset", "Portfolio", "Position",
    "Transaction", "FinanceRiskError", "ValidationError",
    "InsufficientDataError", "PersistenceError", "ConfigurationError",
    "__version__",
]
