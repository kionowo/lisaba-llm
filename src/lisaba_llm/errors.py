"""
Error utilities for lisaba_llm.

This module provides standardized error classes and utilities for error handling,
categorization, and messaging across the LLM service.
"""

import logging
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class ErrorCategory(Enum):
    """Categories for error classification.

    Convention: when no explicit category is supplied, errors default to
    ``PERMANENT``.  This is intentional — unknown errors are assumed
    non-retryable so the system fails fast rather than silently retrying
    something that will never succeed.  Callers that know an error is
    transient or degradable should pass the appropriate category explicitly.
    """

    TRANSIENT = "transient"  # Temporary, retryable errors
    PERMANENT = "permanent"  # Non-retryable errors (also the default)
    DEGRADABLE = "degradable"  # Errors that allow graceful degradation


class FrameworkError(Exception):
    """Base error class for framework errors."""

    def __init__(
        self,
        message: str,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        category: ErrorCategory | None = None,
        retry_after: float | None = None,
    ):
        """
        Initialize framework error.

        Args:
            message: Error message
            code: Error code
            details: Additional error details
            category: Error category (transient, permanent, degradable)
            retry_after: Server-advised minimum delay (seconds) before retrying,
                parsed from a ``Retry-After`` header. Honoured by the LLM retry
                helper for rate-limit / overload responses.
        """
        self.message = message
        self.code = code or self.__class__.__name__
        self.details = details or {}
        self.category = category or ErrorCategory.PERMANENT
        self.retry_after = retry_after
        super().__init__(message)

    def __str__(self) -> str:
        """String representation of the error."""
        if self.code:
            return f"{self.code}: {self.message}"
        return self.message


class ServiceError(FrameworkError):
    """Error raised during service operations."""

    def __init__(
        self,
        message: str,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        category: ErrorCategory | None = None,
    ):
        """Initialize service error."""
        super().__init__(message, code or "SERVICE_ERROR", details, category)


class LLMProviderError(FrameworkError):
    """Error raised during LLM provider operations."""

    def __init__(
        self,
        message: str,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        category: ErrorCategory | None = None,
        retry_after: float | None = None,
    ):
        """Initialize LLM provider error."""
        super().__init__(
            message, code or "LLM_PROVIDER_ERROR", details, category, retry_after
        )


def classify_http_status(status: int) -> ErrorCategory:
    """Map an HTTP status from an LLM provider to a retry category (C11).

    PERMANENT (do NOT retry, caller-side fault): 400 malformed, 401 auth, 403
    authorization, 404 model-not-found, 405, 422 unsupported/invalid params.
    TRANSIENT (retry): 408 timeout, 409 conflict, 429 rate-limit, and 5xx
    server/availability errors. Anything else defaults to PERMANENT (fail fast).
    """
    if status in (408, 409, 429) or 500 <= status <= 599:
        return ErrorCategory.TRANSIENT
    if status in (400, 401, 403, 404, 405, 422) or 400 <= status <= 499:
        return ErrorCategory.PERMANENT
    return ErrorCategory.PERMANENT


def parse_retry_after(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header value (delta-seconds form) to a float.

    Only the numeric delta-seconds form is honoured; an HTTP-date form (rare
    for these APIs) or a malformed value returns ``None``. Clamped to a sane
    ceiling so a hostile/absurd value can't stall a worker indefinitely.
    """
    if not value:
        return None
    try:
        secs = float(value.strip())
    except (TypeError, ValueError):
        return None
    if secs < 0:
        return None
    return min(secs, 120.0)


class ConfigurationError(FrameworkError):
    """Error raised due to configuration issues."""

    def __init__(
        self,
        message: str,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        """Initialize configuration error."""
        super().__init__(
            message,
            code or "CONFIG_ERROR",
            details,
            ErrorCategory.PERMANENT,
        )


def is_transient_error(error: Exception) -> bool:
    """
    Check if an error is transient (retryable).

    Args:
        error: Exception to check

    Returns:
        True if error is transient, False otherwise
    """
    # Check framework errors
    if isinstance(error, FrameworkError):
        return error.category == ErrorCategory.TRANSIENT

    # Check standard library errors
    if isinstance(error, (TimeoutError, ConnectionError, OSError)):
        return True

    return False


def is_permanent_error(error: Exception) -> bool:
    """
    Check if an error is permanent (non-retryable).

    Args:
        error: Exception to check

    Returns:
        True if error is permanent, False otherwise
    """
    # Check framework errors
    if isinstance(error, FrameworkError):
        return error.category == ErrorCategory.PERMANENT

    # Check standard library errors
    if isinstance(error, (ValueError, KeyError, AttributeError, TypeError)):
        return True

    return False


def is_degradable_error(error: Exception) -> bool:
    """
    Check if an error allows graceful degradation.

    Args:
        error: Exception to check

    Returns:
        True if error allows degradation, False otherwise
    """
    # Check framework errors
    if isinstance(error, FrameworkError):
        return error.category == ErrorCategory.DEGRADABLE

    return False


def categorize_error(error: Exception) -> ErrorCategory:
    """
    Categorize an error.

    Args:
        error: Exception to categorize

    Returns:
        ErrorCategory for the error
    """
    if is_transient_error(error):
        return ErrorCategory.TRANSIENT
    if is_permanent_error(error):
        return ErrorCategory.PERMANENT
    if is_degradable_error(error):
        return ErrorCategory.DEGRADABLE
    return ErrorCategory.PERMANENT


def get_actionable_error_message(error: Exception) -> str:
    """
    Get an actionable error message for an error.

    Args:
        error: Exception to get message for

    Returns:
        Actionable error message
    """
    # Framework errors
    if isinstance(error, ConfigurationError):
        return f"Configuration error: {error.message}. Please check your settings."

    if isinstance(error, LLMProviderError):
        return f"LLM provider error: {error.message}. Attempting fallback..."

    # Standard library errors
    if isinstance(error, TimeoutError):
        return "Operation timed out. Retrying..."

    if isinstance(error, ConnectionError):
        return "Connection failed. Retrying..."

    if isinstance(error, ValueError):
        return f"Invalid value: {str(error)}"

    # Default message
    return f"An error occurred: {str(error)}"


def format_error_details(error: Exception) -> dict[str, Any]:
    """
    Format error details for logging and reporting.

    Args:
        error: Exception to format

    Returns:
        Dictionary with formatted error details
    """
    details: dict[str, Any] = {
        "error_type": error.__class__.__name__,
        "error_message": str(error),
        "category": categorize_error(error).value,
        "actionable_message": get_actionable_error_message(error),
    }

    # Add framework error details
    if isinstance(error, FrameworkError):
        details["code"] = error.code
        details["framework_details"] = error.details

    return details
