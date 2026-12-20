"""Typed errors for the Finance Portfolio Risk Platform."""


class FinanceRiskError(Exception):
    """Base error for all platform failures."""


class ValidationError(FinanceRiskError, ValueError):
    """Raised when user-supplied data fails validation."""


class InsufficientDataError(FinanceRiskError, ValueError):
    """Raised when a calculation needs more observations than supplied."""


class PersistenceError(FinanceRiskError, OSError):
    """Raised when saving or loading persisted state fails."""


class ConfigurationError(FinanceRiskError, ValueError):
    """Raised for invalid platform configuration."""
