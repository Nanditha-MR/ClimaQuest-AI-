"""Domain exceptions mapped to consistent HTTP status codes."""

from typing import Any


class ClimaQuestError(Exception):
    """Base application error carrying HTTP status and structured details."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        error_code: str = "climaquest_error",
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details


class NotFoundError(ClimaQuestError):
    """Raised when a requested resource does not exist."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message, status_code=404, error_code="not_found", details=details)


class ValidationError(ClimaQuestError):
    """Raised when domain input fails validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message, status_code=422, error_code="validation_error", details=details)


class ProviderUnavailableError(ClimaQuestError):
    """Raised when an external weather provider fails or is unreachable."""

    def __init__(self, provider: str, message: str, details: Any = None) -> None:
        super().__init__(
            f"Provider '{provider}' unavailable: {message}",
            status_code=503,
            error_code="provider_unavailable",
            details={"provider": provider, **(details if isinstance(details, dict) else {})},
        )


class InsufficientDataError(ClimaQuestError):
    """Raised when there are not enough valid records for analysis."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message, status_code=400, error_code="insufficient_data", details=details)
