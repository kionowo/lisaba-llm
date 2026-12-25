"""
Retry utilities with tenacity-based decorators and backoff strategies.

This module provides retry helpers for resilient async operations with
support for exponential backoff and jitter.
"""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import wraps
from typing import Any, Optional

from .errors import get_actionable_error_message, is_transient_error

logger = logging.getLogger(__name__)


@dataclass
class RetryConfig:
    """Configuration for retry behavior.

    The first five fields drive the exponential-backoff loop used everywhere.
    The remaining fields are opt-in extensions consumed by
    :func:`lisaba.core.utils.retry.async_retry_remote_operation` (and any
    consumer wanting per-attempt timeout / Retry-After / a narrow retry
    predicate around a remote-backend call); every one of them defaults to the
    historical behaviour so existing ``RetryConfig(...)`` call sites — LLM retry
    included — are unaffected.
    """

    max_retries: int = 3
    initial_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True

    # --- opt-in resilience knobs (default off = legacy behaviour) ---
    # Per-attempt timeout: wrap each try in ``asyncio.wait_for`` when set, so a
    # single hung call cannot consume the whole budget. ``None`` = no wrap.
    per_attempt_timeout: Optional[float] = None
    # Honour a server-supplied back-off (HTTP ``Retry-After`` / a 429 error's
    # ``retry_after`` attribute) instead of blind exponential backoff. Duck-typed
    # via ``retry_after_attr`` so no provider SDK needs importing here.
    honor_retry_after: bool = False
    retry_after_attr: str = "retry_after"
    # Cap so a hostile/huge ``Retry-After`` can't stall the caller; and the
    # fallback delay when a rate-limit error carries no usable value.
    retry_after_cap: float = 10.0
    retry_after_default: float = 2.0
    # When set, ONLY these exception types are retried (plus any rate-limit error
    # carrying a retry-after value). ``None`` = fall back to ``is_transient_error``.
    transient_exceptions: Optional[tuple] = None


def get_default_llm_retry_config() -> RetryConfig:
    """
    Get default retry configuration for LLM operations.

    Returns:
        RetryConfig with LLM-optimized defaults
    """
    return RetryConfig(
        max_retries=3,
        initial_delay=1.0,
        max_delay=30.0,
        exponential_base=2.0,
        jitter=True,
    )


def create_retry_decorator(config: RetryConfig) -> Callable[..., Any]:
    """
    Create a retry decorator with the given configuration.

    Args:
        config: RetryConfig with retry parameters

    Returns:
        Decorator function for async functions
    """

    def decorator(func: Callable[..., Awaitable[Any]]) -> Callable[..., Any]:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            return await async_retry_with_backoff(
                func, config, *args, **kwargs
            )

        return wrapper

    return decorator


async def async_retry_with_backoff(
    func: Callable[..., Awaitable[Any]],
    config: RetryConfig,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """
    Execute async function with exponential backoff retry.

    Args:
        func: Async function to execute
        config: RetryConfig with retry parameters
        *args: Positional arguments for func
        **kwargs: Keyword arguments for func

    Returns:
        Result from func

    Raises:
        Exception: If all retries exhausted
    """
    attempt = 0
    last_exception: Exception | None = None

    while attempt < config.max_retries:
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            last_exception = e
            attempt += 1

            if attempt >= config.max_retries:
                logger.error(
                    f"Retry exhausted for {func.__name__} after {attempt} attempts: {e}"
                )
                raise

            # Calculate backoff with jitter
            delay = min(
                config.max_delay,
                config.initial_delay * (config.exponential_base ** (attempt - 1)),
            )

            if config.jitter:
                # Uniform jitter in [0.5*delay, 1.5*delay] — intentional to
                # decorrelate concurrent retries while staying close to the
                # computed backoff value.
                delay = delay * (0.5 + random.random())

            logger.warning(
                f"Retry {attempt}/{config.max_retries} for {func.__name__} "
                f"after {delay:.2f}s: {e}"
            )

            await asyncio.sleep(delay)

    if last_exception is not None:
        raise last_exception
    raise RuntimeError(f"Retry loop completed without result for {func.__name__}")


async def async_retry_llm_operation(
    func: Callable[..., Awaitable[Any]],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """
    Execute LLM operation with retry on transient errors.

    Args:
        func: Async function to execute
        *args: Positional arguments for func
        **kwargs: Keyword arguments for func

    Returns:
        Result from func

    Raises:
        Exception: If all retries exhausted or permanent error
    """
    config = get_default_llm_retry_config()
    attempt = 0
    last_exception: Exception | None = None

    while attempt < config.max_retries:
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            # Don't retry permanent errors
            if not is_transient_error(e):
                logger.error(
                    f"Permanent error in LLM operation {func.__name__}: {e}"
                )
                raise

            last_exception = e
            attempt += 1

            if attempt >= config.max_retries:
                logger.error(
                    f"LLM operation {func.__name__} exhausted retries: {e}"
                )
                raise

            # Calculate backoff
            delay = min(
                config.max_delay,
                config.initial_delay * (config.exponential_base ** (attempt - 1)),
            )

            if config.jitter:
                # Uniform jitter in [0.5*delay, 1.5*delay] — intentional to
                # decorrelate concurrent retries while staying close to the
                # computed backoff value.
                delay = delay * (0.5 + random.random())

            # Honour a server-advised Retry-After (429 / 503) — never wait less
            # than the provider asked us to (C11).
            retry_after = getattr(e, "retry_after", None)
            if retry_after is not None:
                delay = max(delay, float(retry_after))

            logger.warning(
                f"Retrying LLM operation {func.__name__} "
                f"({attempt}/{config.max_retries}) after {delay:.2f}s: "
                f"{get_actionable_error_message(e)}"
            )

            await asyncio.sleep(delay)

    if last_exception is not None:
        raise last_exception
    raise RuntimeError(f"LLM retry loop completed without result for {func.__name__}")


def log_retry_attempt(
    attempt: int,
    max_attempts: int,
    error: Exception,
    delay: float,
    func_name: str,
) -> None:
    """
    Log a retry attempt.

    Args:
        attempt: Current attempt number
        max_attempts: Maximum attempts
        error: Exception that triggered retry
        delay: Delay before next attempt in seconds
        func_name: Name of function being retried
    """
    logger.warning(
        f"Retry {attempt}/{max_attempts} for {func_name} "
        f"after {delay:.2f}s: {get_actionable_error_message(error)}"
    )
