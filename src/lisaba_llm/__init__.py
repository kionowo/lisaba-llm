"""Lisaba LLM Service - Standalone LLM service with adaptive provider selection."""

from .errors import (
    ConfigurationError,
    ErrorCategory,
    FrameworkError,
    LLMProviderError,
    ServiceError,
    categorize_error,
    get_actionable_error_message,
    is_degradable_error,
    is_permanent_error,
    is_transient_error,
)
from .llm_service import LLMConfig, LLMProvider, LLMService
from .retry import (
    RetryConfig,
    async_retry_llm_operation,
    async_retry_with_backoff,
    create_retry_decorator,
    get_default_llm_retry_config,
)

__version__ = "0.1.0"
__all__ = [
    # Main service
    "LLMService",
    "LLMConfig",
    "LLMProvider",
    # Errors
    "FrameworkError",
    "ServiceError",
    "LLMProviderError",
    "ConfigurationError",
    "ErrorCategory",
    "is_transient_error",
    "is_permanent_error",
    "is_degradable_error",
    "categorize_error",
    "get_actionable_error_message",
    # Retry
    "RetryConfig",
    "get_default_llm_retry_config",
    "async_retry_with_backoff",
    "async_retry_llm_operation",
    "create_retry_decorator",
]
