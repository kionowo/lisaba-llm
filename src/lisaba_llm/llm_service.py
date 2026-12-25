"""
Adaptive LLM Service

This service automatically detects and uses the best available LLM provider:
1. PRIORITY 0: Online APIs (OpenAI, Anthropic) if API keys available
2. PRIORITY 1: Local LLM server (Mistral 7B via llama-server)
3. PRIORITY 2: Local Ollama
4. PRIORITY 3: Graceful degradation to pattern-based responses

Key Features:
- Automatic provider detection and selection
- Seamless fallback between providers
- Performance optimization and caching
- Comprehensive metrics and observability
- Consistent API regardless of provider
- Interaction-agnostic: works with text, voice, video, and future modalities

Multi-Modal Support:
- Accepts generic message format: List[Dict[str, str]]
- Compatible with IInteractionAdapter implementations
- No assumptions about input modality (text, voice, video)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv

from .errors import (
    ConfigurationError,
    ErrorCategory,
    LLMProviderError,
    ServiceError,
    classify_http_status,
    parse_retry_after,
)

logger = logging.getLogger(__name__)


def _anthropic_error_to_llm(exc: Exception) -> LLMProviderError:
    """Translate an Anthropic SDK exception into a classified LLMProviderError.

    Maps HTTP status → retry category (C11): 429/5xx/connection/timeout are
    TRANSIENT (retryable, honouring Retry-After); 400/401/403/422 are PERMANENT
    (caller error — no retry, no provider-health penalty).
    """
    if isinstance(exc, LLMProviderError):
        return exc
    try:
        import anthropic

        if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
            return LLMProviderError(
                f"Anthropic connection/timeout: {exc}",
                category=ErrorCategory.TRANSIENT,
            )
    except Exception:  # pragma: no cover - anthropic not importable
        pass
    status = getattr(exc, "status_code", None)
    if status is not None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", {}) or {}
        return LLMProviderError(
            f"Anthropic API error: {status} - {exc}",
            category=classify_http_status(int(status)),
            retry_after=parse_retry_after(headers.get("retry-after")),
        )
    return LLMProviderError(f"Anthropic error: {exc}", category=ErrorCategory.PERMANENT)

# PRIVACY: All OpenAI-compatible API calls include store=False to prevent
# provider-side logging of request/response data. This is required for
# ISO 27001, SOC 2, and GDPR compliance. Do NOT remove this.

MAX_STREAM_CHUNKS = 50_000


#: How long a fruitless local-provider detection is believed before looking
#: again. Short enough that a server coming up is noticed within a minute,
#: long enough that a providerless deployment is not probing per request.
_DETECTION_RETRY_SECONDS = 30.0


def _safe_float(env_var: str, default: str) -> float:
    """Parse a float from an environment variable, falling back to *default* on error."""
    try:
        return float(os.getenv(env_var, default))
    except (ValueError, TypeError):
        return float(default)


def _safe_int(env_var: str, default: str) -> int:
    """Parse an int from an environment variable, falling back to *default* on error."""
    try:
        return int(os.getenv(env_var, default))
    except (ValueError, TypeError):
        return int(default)


@dataclass
class LLMConfig:
    """Configuration for LLMService — all values overridable via constructor or env vars."""

    # The application's model for requests that name none (LLM_MODEL). None:
    # every request names its model — lisaba never chooses one.
    model: str | None = None
    temperature: float = 0.7  # Default temperature
    timeout_health: float = 1.0  # Health check timeout (seconds)
    timeout_chat: float = 120.0  # Chat completion timeout (seconds)
    timeout_embedding: float = 60.0  # Embedding timeout (seconds)
    timeout_streaming: float = 60.0  # Streaming timeout (seconds)
    # The application's embedding model (LLM_EMBEDDING_MODEL). None: an
    # embedding call raises ConfigurationError — lisaba never chooses one.
    embedding_model: str | None = None
    max_context_history: int = 3  # Max conversation history entries for context
    store_api_calls: bool = False  # Default: never store. Override only if explicitly needed.

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Create config from environment variables with sensible defaults."""
        return cls(
            model=os.getenv("LLM_MODEL"),
            temperature=_safe_float("LLM_TEMPERATURE", "0.7"),
            timeout_health=_safe_float("LLM_TIMEOUT_HEALTH", "1"),
            timeout_chat=_safe_float("LLM_TIMEOUT_CHAT", "120"),
            timeout_embedding=_safe_float("LLM_TIMEOUT_EMBEDDING", "60"),
            timeout_streaming=_safe_float("LLM_TIMEOUT_STREAMING", "60"),
            embedding_model=os.getenv("LLM_EMBEDDING_MODEL") or None,
            max_context_history=_safe_int("LLM_MAX_CONTEXT_HISTORY", "3"),
            store_api_calls=os.getenv("LLM_STORE_API_CALLS", "").lower() in ("1", "true", "yes"),
        )


@dataclass
class LLMProvider:
    """Configuration for an LLM provider."""

    name: str
    type: str  # "local", "openai", "anthropic", "mistral", "google", "xai", "alibaba", "deepseek", "meta"
    base_url: str
    # The model the application configured (LLMConfig.model / LLM_MODEL), or
    # None: lisaba has no model of its own for any provider.
    model: str | None
    api_key: str | None = None
    available: bool = False
    response_time: float = 0.0
    priority: int = 0  # Lower = higher priority


def _refuse_tier(kwargs: dict[str, Any]) -> None:
    """``tier=`` was lisaba's own model choice per capability; it is gone."""
    if "tier" in kwargs:
        raise ConfigurationError(
            "tier= is not supported: name the model (model=) or configure the "
            "application's model; lisaba never chooses one."
        )


def request_model(provider: Any, model: str | None = None) -> str:
    """The model a request runs on: the one it names, else the one the
    application configured for *provider*. Neither is a
    :class:`ConfigurationError` — the model is the application's choice,
    never the framework's."""
    chosen = (model or getattr(provider, "model", None) or "").strip()
    if not chosen:
        raise ConfigurationError(
            f"No model for {getattr(provider, 'name', 'this provider')}: pass model= "
            "or configure the application's model (LLMConfig.model / LLM_MODEL). "
            "lisaba never chooses a model."
        )
    return chosen


@dataclass
class _ProviderHealth:
    """Tracks provider health for smart fallback without permanent overwrite."""

    failure_count: int = 0
    last_failure_time: float = 0.0
    cooldown_seconds: float = 60.0  # Re-try degraded provider after this period

    def record_failure(self) -> None:
        self.failure_count += 1
        self.last_failure_time = time.monotonic()

    def is_in_cooldown(self) -> bool:
        if self.failure_count == 0:
            return False
        return (time.monotonic() - self.last_failure_time) < self.cooldown_seconds

    def reset(self) -> None:
        self.failure_count = 0
        self.last_failure_time = 0.0


class LLMService:
    """
    Adaptive LLM service that automatically selects the best available provider.

    Provider Priority:
    1. Online APIs (OpenAI, Anthropic, Mistral, etc. if API keys available)
    2. Local LLM server (localhost:8080 or localhost:11434)
    3. Graceful degradation to pattern-based responses

    Use ``LLMService.create()`` for async provider detection, or construct
    directly (no network I/O) and let detection happen lazily on first call.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        api_key_override: str | None = None,
        provider_override: str | None = None,
    ) -> None:
        # Load environment variables for API keys
        load_dotenv()
        load_dotenv(".env.local")
        load_dotenv(".env.local-llm")  # Load LLM provider API keys

        self.config = config or LLMConfig.from_env()
        # Explicit per-instance credential (e.g. BYOK: a tenant's own key). When
        # set it takes precedence over LLM_* env vars in provider detection, so a
        # caller can build a service bound to a specific key WITHOUT mutating the
        # process environment (which is shared/unsafe under concurrency).
        self._api_key_override = api_key_override
        self._provider_override = (provider_override or "").lower() or None
        self.providers: list[LLMProvider] = []
        self.active_provider: LLMProvider | None = None
        self.fallback_enabled: bool = True
        self._providers_detected: bool = False
        #: When the last local-provider detection ran, so a fruitless one is
        #: retried after a bounded wait instead of never.
        self._last_detection_at: float | None = None
        self._detection_lock: asyncio.Lock = asyncio.Lock()
        self._provider_lock: asyncio.Lock = asyncio.Lock()
        self._provider_health: dict[str, _ProviderHealth] = {}
        # Shared, lifecycle-managed network clients (C11): one bounded aiohttp
        # session + one Anthropic SDK client per (base_url, key), reused across
        # calls/attempts instead of a fresh session/pool every request. Closed in
        # close(). Created lazily inside the running loop.
        self._aiohttp_session: Any | None = None
        self._session_lock: asyncio.Lock = asyncio.Lock()
        self._anthropic_clients: dict[tuple[str, str], Any] = {}
        self._metrics_lock: asyncio.Lock = asyncio.Lock()
        self.metrics: dict[str, Any] = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "provider_usage": {},
            "fallback_count": 0,
            "avg_response_time": 0.0,
        }

        # Cloudflare AI Gateway opt-in routing
        self._cf_gateway_url = os.getenv("CF_AI_GATEWAY_URL", "").rstrip("/") or None
        if self._cf_gateway_url:
            logger.info("Cloudflare AI Gateway active: %s", self._cf_gateway_url)
        else:
            logger.info("Cloudflare AI Gateway bypassed (CF_AI_GATEWAY_URL not set)")

        # Only detect online providers (no network I/O)
        self._detect_online_providers()
        self._select_active_provider()

        if self.active_provider:
            self._providers_detected = True

        logger.info(f"LLMService initialized with {len(self.providers)} providers")
        if self.active_provider:
            logger.info(
                f"Active provider: {self.active_provider.name} ({self.active_provider.type})"
            )
        else:
            logger.info("No online providers found; local detection deferred to first request")

    @classmethod
    async def create(
        cls,
        *,
        api_key_override: str | None = None,
        provider_override: str | None = None,
    ) -> LLMService:
        """Async factory that performs full provider detection including local servers.

        Use this instead of ``LLMService()`` when you need local server
        detection at startup without blocking the event loop.

        ``api_key_override``/``provider_override`` bind the service to an explicit
        key (BYOK) instead of the LLM_* env vars — used to build a per-tenant
        service without touching the shared process environment.

        Returns:
            Fully initialized LLMService with all providers detected.
        """
        service = cls(
            api_key_override=api_key_override,
            provider_override=provider_override,
        )
        await service._ensure_providers_detected()
        return service

    def _detection_retry_due(self) -> bool:
        """Whether enough time has passed to look for a provider again."""
        if self._last_detection_at is None:
            return True
        return (time.monotonic() - self._last_detection_at) >= _DETECTION_RETRY_SECONDS

    async def is_ready(self) -> bool:
        """Can this service actually reach a provider that would answer?

        Detection is LAZY: constructing the service finds the online providers
        an API key implies and defers local ones to the first request. So a
        service object exists long before anybody knows whether a single
        provider is available, and "the object is there" — which is all a
        health check could see — says nothing about whether a message can be
        answered.

        This completes the detection and reports whether an available provider
        was selected. It sends **no completion**: nothing here is billable, and
        a readiness probe that generated a token would put a price on being
        watched.
        """
        try:
            await self._ensure_providers_detected()
        except Exception as e:  # detection reaches the network; it can fail
            logger.warning("LLM provider detection failed during readiness: %s", e)
            return False
        provider = self.active_provider
        return provider is not None and bool(getattr(provider, "available", False))

    async def _ensure_providers_detected(self) -> None:
        """Detect local providers on first use, and again if none was found.

        **A detection that found nothing used to be final.** ``_providers_detected``
        was set whatever the outcome, so a deployment whose local server was
        still starting — or briefly unreachable — stayed providerless until
        somebody restarted the process. The server was back a minute later and
        the service never looked again.

        A detection that SELECTED a provider is cached for good. One that found
        none is retried, but not on every request: the next attempt waits
        ``_DETECTION_RETRY_SECONDS``, and concurrent callers coalesce on the
        same lock, so a burst on a providerless deployment probes once.
        """
        if self._providers_detected:
            return
        if not self._detection_retry_due():
            return

        async with self._detection_lock:
            if self._providers_detected or not self._detection_retry_due():
                return

            await self._detect_local_providers()
            self.providers.sort(key=lambda p: p.priority)
            self._select_active_provider()
            self._last_detection_at = time.monotonic()
            # Only a detection that found somebody to talk to is final.
            self._providers_detected = self.active_provider is not None

            logger.info(f"Detected {len(self.providers)} LLM providers:")
            for provider in self.providers:
                status = "available" if provider.available else "unavailable"
                logger.info(
                    f"  [{status}] {provider.name} ({provider.type}) - Priority {provider.priority}"
                )

    async def _detect_local_providers(self) -> None:
        """Detect local LLM servers (async, non-blocking)."""
        import aiohttp

        # Test llama-server (port 8080). A local server runs the application's
        # configured model too: lisaba names none.
        provider = await self._test_local_server_async(
            name="Local llama-server",
            base_url="http://localhost:8080",
            model=self.config.model,
            health_endpoint="/health",
            priority=1,
        )
        if provider:
            self.providers.append(provider)

        # Test Ollama (port 11434)
        provider = await self._test_local_server_async(
            name="Local Ollama",
            base_url="http://localhost:11434",
            model=self.config.model,
            health_endpoint="/api/tags",
            priority=2,
        )
        if provider:
            self.providers.append(provider)

    async def _test_local_server_async(
        self, name: str, base_url: str, model: str | None, health_endpoint: str, priority: int
    ) -> LLMProvider | None:
        """Test if a local LLM server is available (async, non-blocking)."""
        import aiohttp

        try:
            start_time = time.time()
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{base_url}{health_endpoint}",
                    timeout=aiohttp.ClientTimeout(total=self.config.timeout_health),
                ) as response:
                    response_time = time.time() - start_time

                    if response.status == 200:
                        provider = LLMProvider(
                            name=name,
                            type="local",
                            base_url=base_url,
                            model=model,
                            available=True,
                            response_time=response_time,
                            priority=priority,
                        )
                        logger.debug(f"Local server detected: {name} ({response_time:.3f}s)")
                        return provider
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            logger.debug(f"Local server not available: {name} - {e}")

        return None

    # Provider registry: type -> transport metadata. No model: which model a
    # request runs on is the application's choice (LLMConfig.model / LLM_MODEL
    # or a per-request ``model=``), never lisaba's.
    # Providers using OpenAI-compatible APIs reuse _call_openai_provider.
    # Anthropic has its own protocol and uses _call_anthropic_provider.
    # Data retention policies per provider:
    #   "store_param"  — provider honors OpenAI's store=False parameter
    #   "no_logging"   — provider does not log API calls by default (e.g., Anthropic)
    #   "unknown"      — provider's logging policy is undocumented; store=False sent but may be ignored
    #   "sovereign"    — data may be subject to foreign jurisdiction (China, etc.); Sovereignty-plan customers should avoid
    # cf_slug: Cloudflare AI Gateway provider slug. When CF_AI_GATEWAY_URL is set,
    #   the provider's base_url becomes {CF_AI_GATEWAY_URL}/{cf_slug}.
    _PROVIDER_REGISTRY: dict[str, dict[str, Any]] = {
        "openai": {
            "base_url": "https://api.openai.com/v1",
            "cf_slug": "openai",
            "key_prefix": "sk-",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "store_param",  # Honors store=False
        },
        "anthropic": {
            "base_url": "https://api.anthropic.com",
            "cf_slug": "anthropic",
            "key_prefix": "sk-ant-",
            "sdk": "anthropic",
            "call_type": "anthropic",
            "data_retention": "no_logging",  # Does not log API data by default
        },
        "mistral": {
            "base_url": "https://api.mistral.ai/v1",
            "cf_slug": "mistral",
            "key_prefix": "",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "unknown",  # EU-based; store=False sent but behavior undocumented
        },
        "google": {
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "cf_slug": "google-ai-studio",
            "key_prefix": "AIza",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "unknown",  # Google Cloud data policies apply; store=False may be ignored
        },
        "xai": {
            "base_url": "https://api.x.ai/v1",
            "cf_slug": "grok",
            "key_prefix": "xai-",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "unknown",  # store=False sent; xAI retention policy undocumented
        },
        "alibaba": {
            "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            "cf_slug": "alibaba",
            "key_prefix": "sk-",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "sovereign",  # China jurisdiction; data may be stored/accessed per Chinese law
        },
        "deepseek": {
            "base_url": "https://api.deepseek.com/v1",
            "cf_slug": "deepseek",
            "key_prefix": "sk-",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "sovereign",  # China jurisdiction; data may be stored/accessed per Chinese law
        },
        "meta": {
            "base_url": "https://api.llama.com/compat/v1",
            "cf_slug": "meta",
            "key_prefix": "",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "unknown",  # Meta/Llama API retention policy undocumented
        },
        "moonshot": {
            "base_url": "https://api.moonshot.cn/v1",
            "cf_slug": "moonshot",
            "key_prefix": "",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "sovereign",  # China jurisdiction; data may be stored/accessed per Chinese law
        },
        "zai": {
            # z.ai (Zhipu AI), GLM family. The international endpoint is the default;
            # for the China platform set LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
            "base_url": "https://api.z.ai/api/paas/v4",
            "cf_slug": "zai",
            "key_prefix": "",  # z.ai keys have no stable distinctive prefix; select via LLM_PROVIDER=zai
            "sdk": "openai",  # OpenAI-compatible API
            "call_type": "openai",
            "data_retention": "sovereign",  # Zhipu AI / China jurisdiction; data may be stored/accessed per Chinese law
        },
        "minimax": {
            "base_url": "https://api.minimax.chat/v1",
            "cf_slug": "minimax",
            "key_prefix": "",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "sovereign",  # China jurisdiction; data may be stored/accessed per Chinese law
        },
        "nvidia": {
            "base_url": "https://integrate.api.nvidia.com/v1",
            "cf_slug": "nvidia",
            "key_prefix": "nvapi-",
            "sdk": "openai",
            "call_type": "openai",
            "data_retention": "unknown",  # NVIDIA enterprise; likely configurable per account
        },
    }

    def _detect_online_providers(self) -> None:
        """Detect online API providers (no network I/O).

        Canonical env vars:
        - LLM_API_KEY: API key for the LLM provider
        - LLM_MODEL: model name (e.g. gpt-4o-mini, claude-sonnet-4-20250514)
        - LLM_PROVIDER: explicit provider selection (openai, anthropic, mistral,
            google, xai, alibaba, deepseek, meta, moonshot, minimax, nvidia, zai).
            If not set, auto-detected from key prefix.
        """
        # Explicit per-instance override (BYOK) wins over env, so a per-tenant
        # service never depends on process-global LLM_* vars.
        llm_api_key = self._api_key_override or (
            os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        )
        if not llm_api_key:
            return

        explicit_provider = self._provider_override or os.getenv("LLM_PROVIDER", "").lower()

        if explicit_provider:
            if explicit_provider in self._PROVIDER_REGISTRY:
                self._add_provider(explicit_provider, llm_api_key)
            else:
                supported = ", ".join(sorted(self._PROVIDER_REGISTRY.keys()))
                logger.warning(f"Unknown LLM_PROVIDER '{explicit_provider}'. Supported: {supported}")
            return

        # Auto-detect from key prefix (most specific first)
        _PREFIX_ORDER = [
            ("sk-ant-", "anthropic"),
            ("AIza", "google"),
            ("xai-", "xai"),
            ("nvapi-", "nvidia"),
            ("sk-", "openai"),  # last among sk- prefixes (most generic)
        ]
        for prefix, provider_type in _PREFIX_ORDER:
            if prefix and llm_api_key.startswith(prefix):
                self._add_provider(provider_type, llm_api_key)
                return

        logger.warning(
            "LLM_API_KEY set but provider could not be auto-detected from key prefix. "
            "Set LLM_PROVIDER explicitly. Supported: " + ", ".join(sorted(self._PROVIDER_REGISTRY.keys()))
        )

    def _add_provider(self, provider_type: str, api_key: str) -> None:
        """Register a provider from the registry."""
        info = self._PROVIDER_REGISTRY[provider_type]

        # Verify SDK is available
        sdk = info["sdk"]
        try:
            __import__(sdk)
        except ImportError:
            logger.warning(
                f"LLM_API_KEY is set for {provider_type} but {sdk} package is not installed. "
                f"Install with: pip install {sdk}"
            )
            return

        # The application's model, or none: a request then names its own.
        model = (self.config.model or "").strip() or None

        # Route through Cloudflare AI Gateway when configured.
        # Uses the explicit cf_slug from the registry to construct the gateway URL,
        # preserving the provider's direct base_url as the no-gateway default.
        base_url = info["base_url"]
        if self._cf_gateway_url:
            cf_slug = info.get("cf_slug", provider_type)
            base_url = f"{self._cf_gateway_url}/{cf_slug}"
            logger.debug(
                "Routing %s through CF AI Gateway (slug=%s): %s",
                provider_type, cf_slug, base_url,
            )

        # Explicit per-deployment endpoint override wins over both the registry
        # default and the CF gateway. Lets a deployment point an OpenAI-compatible
        # provider at an alternate/regional/self-hosted endpoint without code
        # changes — e.g. z.ai China: LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
        base_url_override = os.getenv("LLM_BASE_URL")
        if base_url_override:
            base_url = base_url_override.rstrip("/")
            logger.debug("Overriding %s base_url via LLM_BASE_URL: %s", provider_type, base_url)

        # Wire protocol ("flavor") = which _call_ method handles the request.
        # Defaults to the registry's call_type, but a deployment can force it via
        # LLM_API_FLAVOR (openai|anthropic). Lets an OpenAI-compatible provider that
        # also exposes an Anthropic-compatible endpoint be driven natively — e.g.
        # z.ai GLM:  LLM_API_FLAVOR=anthropic  LLM_BASE_URL=https://api.z.ai/api/anthropic
        call_type = info["call_type"]
        flavor_override = os.getenv("LLM_API_FLAVOR", "").lower()
        if flavor_override:
            if flavor_override in ("openai", "anthropic"):
                if flavor_override != info["sdk"] and flavor_override == "anthropic":
                    # Anthropic flavor requires the anthropic SDK; verify before committing.
                    try:
                        __import__("anthropic")
                    except ImportError:
                        logger.warning(
                            "LLM_API_FLAVOR=anthropic for %s but the anthropic package is not "
                            "installed; falling back to the registry default (%s). "
                            "Install with: pip install anthropic",
                            provider_type, call_type,
                        )
                        flavor_override = ""
                if flavor_override:
                    call_type = flavor_override
                    logger.debug("Overriding %s wire protocol via LLM_API_FLAVOR: %s", provider_type, call_type)
            else:
                logger.warning(
                    "Ignoring invalid LLM_API_FLAVOR '%s' (expected 'openai' or 'anthropic')",
                    flavor_override,
                )

        # The provider's name carries no model: the model is per request, and
        # a name that showed one read as the model every call ran on.
        self.providers.append(LLMProvider(
            name=provider_type.capitalize(),
            type=call_type,  # "openai" or "anthropic" — determines which _call_ method
            base_url=base_url,
            model=model,
            api_key=api_key,
            available=True,
            priority=0,
        ))
        logger.debug(f"{provider_type.capitalize()} provider registered — model={model}, base_url={base_url}")

    def _select_active_provider(self) -> None:
        """Select the best available provider.

        NOTE: When called from an async context, the caller must hold
        ``self._provider_lock`` to prevent concurrent mutations of
        ``active_provider``.  The ``__init__`` and ``_ensure_providers_detected``
        paths are single-threaded so they call this without the lock.
        """
        available_providers = [p for p in self.providers if p.available]

        if available_providers:
            self.active_provider = available_providers[0]  # Highest priority
            logger.info(f"Selected active provider: {self.active_provider.name}")

            # Warn about data retention risks
            registry_entry = self._PROVIDER_REGISTRY.get(self.active_provider.type, {})
            retention = registry_entry.get("data_retention", "unknown")
            if retention == "sovereign":
                logger.warning(
                    "Provider '%s' is in a foreign jurisdiction (data_retention=sovereign). "
                    "Data sent to this provider may be stored/accessed per local law. "
                    "Not recommended for Harmony/Sovereignty plans or sensitive workloads.",
                    self.active_provider.name,
                )
            elif retention == "unknown":
                logger.info(
                    "Provider '%s' has undocumented data retention policy. "
                    "store=False is sent but may be ignored. Review provider's privacy policy.",
                    self.active_provider.name,
                )
        else:
            self.active_provider = None
            logger.warning("No available LLM providers")

    async def _get_aiohttp_session(self) -> Any:
        """Return the shared aiohttp session, creating it lazily (C11).

        One bounded-pool session reused across all HTTP provider calls and
        retries, instead of `aiohttp.ClientSession()` per attempt. Closed in
        :meth:`close`.
        """
        import aiohttp

        session = self._aiohttp_session
        if session is not None and not session.closed:
            return session
        async with self._session_lock:
            session = self._aiohttp_session
            if session is None or session.closed:
                connector = aiohttp.TCPConnector(
                    limit=int(os.getenv("LISABA_LLM_HTTP_POOL_LIMIT", "100")),
                    limit_per_host=int(os.getenv("LISABA_LLM_HTTP_POOL_LIMIT_PER_HOST", "20")),
                )
                self._aiohttp_session = aiohttp.ClientSession(connector=connector)
            return self._aiohttp_session

    def _get_anthropic_client(self, base_url: str | None, api_key: str) -> Any:
        """Return a cached Anthropic SDK client per (base_url, key) (C11)."""
        import anthropic

        key = (base_url or "", api_key)
        client = self._anthropic_clients.get(key)
        if client is None:
            kwargs: dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            client = anthropic.AsyncAnthropic(**kwargs)
            self._anthropic_clients[key] = client
        return client

    @staticmethod
    def _penalizes_provider_health(error: Exception) -> bool:
        """Whether an error reflects genuine PROVIDER availability trouble and so
        should count against provider health (C11).

        Transient (429/5xx/timeout/connection) and degradable errors do; caller
        errors (400/401/403/422 → permanent) do NOT — a bad API key or malformed
        request must not push an otherwise-healthy provider into cooldown.
        """
        from .errors import is_degradable_error, is_transient_error

        return is_transient_error(error) or is_degradable_error(error)

    async def close(self) -> None:
        """Close shared network clients. Call at application shutdown (C11)."""
        session = self._aiohttp_session
        self._aiohttp_session = None
        if session is not None and not session.closed:
            await session.close()
        clients = list(self._anthropic_clients.values())
        self._anthropic_clients.clear()
        for client in clients:
            aclose = getattr(client, "aclose", None) or getattr(client, "close", None)
            if aclose is not None:
                try:
                    result = aclose()
                    if hasattr(result, "__await__"):
                        await result
                except Exception:  # pragma: no cover - best-effort cleanup
                    pass

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int = 150,
        model: str | None = None,
        trace: Any | None = None,
        timeout: float | None = None,
        response_format: dict | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Generate chat completion using the best available provider.

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (default: config value)
            max_tokens: Maximum tokens to generate
            model: The model to run on. Without it, the application's
                configured model (LLMConfig.model / LLM_MODEL); with neither,
                :class:`ConfigurationError` — lisaba never chooses a model.
            trace: Optional tracing object
            timeout: Optional timeout override in seconds (uses config default if None)
            response_format: Optional structured-output directive forwarded
                to OpenAI-compatible providers (json_object / json_schema).
                Anthropic and Ollama backends ignore this — Anthropic uses
                the tool-mode surface and Ollama's /api/generate has no
                equivalent. The kwarg is preserved through fallback chains
                so a Tier-1 → Tier-2 → Tier-3 schema-relaxation ladder
                (driven by the caller's own router) keeps
                working even when the active provider rotates mid-request.
            **kwargs: Additional parameters for forward-compatibility (no
                provider currently consumes anything beyond response_format).

        Returns:
            Generated response text
        """
        if not messages:
            raise ValueError("messages must not be empty")
        for msg in messages:
            if "role" not in msg or "content" not in msg:
                raise ValueError("Each message must have 'role' and 'content' keys")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if temperature is None:
            temperature = self.config.temperature
        temperature = max(0.0, min(2.0, temperature))
        # Ensure providers are detected (lazy async detection)
        await self._ensure_providers_detected()

        async with self._metrics_lock:
            self.metrics["total_requests"] = int(self.metrics["total_requests"]) + 1
        start_time = time.time()
        try:
            _refuse_tier(kwargs)
        except ConfigurationError:
            async with self._metrics_lock:
                self.metrics["failed_requests"] = int(self.metrics["failed_requests"]) + 1
            raise

        # Snapshot the active provider and health state under the lock to
        # prevent concurrent mutations from other coroutines.
        async with self._provider_lock:
            active = self.active_provider
            if not active:
                self.metrics["failed_requests"] = int(self.metrics["failed_requests"]) + 1
                raise ServiceError("No LLM providers available", category=ErrorCategory.PERMANENT)
            health = self._provider_health.get(active.name)
            skip_active = bool(health and health.is_in_cooldown())

        # A request with no model, on an application that configured none, is
        # the application's mistake to fix: refused here, never sent with a
        # model lisaba picked, and never hidden behind a fallback's failure.
        try:
            request_model(active, model)
        except ConfigurationError:
            async with self._metrics_lock:
                self.metrics["failed_requests"] = int(self.metrics["failed_requests"]) + 1
            raise

        if skip_active:
            # Active provider is degraded, try fallbacks first
            logger.info(f"Active provider {active.name} is in cooldown, trying fallbacks")
        else:
            try:
                response = await self._call_provider(
                    active, messages, temperature, max_tokens, trace, model, timeout,
                    response_format=response_format,
                )

                # Reset health on success (under lock)
                async with self._provider_lock:
                    if active.name in self._provider_health:
                        self._provider_health[active.name].reset()

                # Update metrics
                response_time = time.time() - start_time
                async with self._metrics_lock:
                    successful = int(self.metrics["successful_requests"]) + 1
                    self.metrics["successful_requests"] = successful
                    avg_rt = float(self.metrics["avg_response_time"])
                    self.metrics["avg_response_time"] = (
                        avg_rt * (successful - 1) + response_time
                    ) / successful

                    provider_name = active.name
                    usage: dict[str, Any] = self.metrics["provider_usage"]
                    usage[provider_name] = usage.get(provider_name, 0) + 1

                return response

            except Exception as e:
                logger.warning(f"Active provider {active.name} failed: {e}")
                # Track failure (under lock) ONLY for genuine provider-availability
                # errors — a caller error (bad key / malformed request) must not
                # push a healthy provider into cooldown (C11). Fallbacks are still
                # tried (a per-provider auth error may succeed on another).
                if self._penalizes_provider_health(e):
                    async with self._provider_lock:
                        if active.name not in self._provider_health:
                            self._provider_health[active.name] = _ProviderHealth()
                        self._provider_health[active.name].record_failure()

        # Try fallback providers (do NOT permanently overwrite active_provider)
        if self.fallback_enabled:
            for provider in self.providers:
                if provider is active:
                    continue
                if not provider.available:
                    continue
                async with self._provider_lock:
                    p_health = self._provider_health.get(provider.name)
                    if p_health and p_health.is_in_cooldown():
                        continue

                try:
                    logger.info(f"Trying fallback provider: {provider.name}")
                    response = await self._call_provider(
                        provider, messages, temperature, max_tokens, trace, model, timeout,
                        response_format=response_format,
                    )

                    # Reset health on success (under lock)
                    async with self._provider_lock:
                        if provider.name in self._provider_health:
                            self._provider_health[provider.name].reset()

                    # Update metrics
                    async with self._metrics_lock:
                        self.metrics["successful_requests"] = (
                            int(self.metrics["successful_requests"]) + 1
                        )
                        self.metrics["fallback_count"] = (
                            int(self.metrics["fallback_count"]) + 1
                        )

                        provider_name = provider.name
                        usage = self.metrics["provider_usage"]
                        usage[provider_name] = usage.get(provider_name, 0) + 1

                    # Do NOT mutate self.active_provider on fallback success.
                    # The primary provider will be re-tried on next request
                    # once its cooldown expires.
                    logger.info(
                        f"Fallback provider {provider.name} succeeded "
                        f"(primary {active.name if active else 'none'} will be retried after cooldown)"
                    )

                    return response

                except Exception as fallback_error:
                    logger.warning(
                        f"Fallback provider {provider.name} failed: {fallback_error}"
                    )
                    # Only penalize health for genuine availability failures (C11).
                    if self._penalizes_provider_health(fallback_error):
                        async with self._provider_lock:
                            if provider.name not in self._provider_health:
                                self._provider_health[provider.name] = _ProviderHealth()
                            self._provider_health[provider.name].record_failure()
                    continue

        # All providers failed
        async with self._metrics_lock:
            self.metrics["failed_requests"] = int(self.metrics["failed_requests"]) + 1
        raise ServiceError("All LLM providers failed")

    async def _call_provider(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        trace: Any | None,
        model: str | None = None,
        timeout: float | None = None,
        response_format: dict | None = None,
    ) -> str:
        """Call a specific LLM provider on the request's model, or the
        application's (:func:`request_model`): never one lisaba picked, and
        never another one when the named model is unavailable."""
        effective_model = request_model(provider, model)
        if provider.type == "local":
            return await self._call_local_provider(
                provider, messages, temperature, max_tokens, trace,
                model=effective_model, timeout=timeout,
                response_format=response_format,
            )
        elif provider.type == "openai":
            return await self._call_openai_provider(
                provider, messages, temperature, max_tokens, trace,
                model=effective_model, timeout=timeout,
                response_format=response_format,
            )
        elif provider.type == "anthropic":
            return await self._call_anthropic_provider(
                provider, messages, temperature, max_tokens, trace,
                model=effective_model, timeout=timeout,
            )
        else:
            raise ConfigurationError(f"Unknown provider type: {provider.type}")

    async def _call_local_provider(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        trace: Any | None,
        model: str | None = None,
        timeout: float | None = None,
        response_format: dict | None = None,
    ) -> str:
        """Call local LLM server (non-blocking)."""
        import aiohttp

        effective_model = request_model(provider, model)
        effective_timeout = timeout or self.config.timeout_chat

        parsed_port = urlparse(provider.base_url).port

        if parsed_port == 8080:
            # llama-server (OpenAI-compatible API)
            payload: dict[str, Any] = {
                "model": effective_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
                "store": self.config.store_api_calls,  # Privacy: never log API calls on provider side
            }
            if response_format is not None:
                # llama-server supports OpenAI-style response_format
                # (json_object; json_schema honored on recent builds).
                payload["response_format"] = response_format

            session = await self._get_aiohttp_session()
            async with session.post(
                f"{provider.base_url}/v1/chat/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=effective_timeout),
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    choices = result.get("choices", [])
                    if not choices:
                        raise LLMProviderError(
                            "Local server returned no choices",
                            category=ErrorCategory.TRANSIENT,
                        )
                    content: str = (
                        choices[0]
                        .get("message", {})
                        .get("content", "")
                    )
                    return content.strip()
                else:
                    error_text = await response.text()
                    raise LLMProviderError(
                        f"Local server error: {response.status} - {error_text}",
                        category=ErrorCategory.TRANSIENT,
                    )

        elif parsed_port == 11434:
            # Ollama API
            # Convert messages to single prompt for Ollama
            prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])

            payload = {
                "model": effective_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            }

            session = await self._get_aiohttp_session()
            async with session.post(
                f"{provider.base_url}/api/generate",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=effective_timeout),
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    resp_text: str = result.get("response", "")
                    return resp_text.strip()
                else:
                    error_text = await response.text()
                    raise LLMProviderError(
                        f"Ollama error: {response.status} - {error_text}",
                        category=ErrorCategory.TRANSIENT,
                    )

        raise ConfigurationError(f"Unknown local provider URL: {provider.base_url}")

    async def _call_openai_provider(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        trace: Any | None,
        model: str | None = None,
        timeout: float | None = None,
        response_format: dict | None = None,
    ) -> str:
        """Call OpenAI API with classifying retry logic (C11)."""
        from .errors import get_actionable_error_message
        from .retry import async_retry_llm_operation

        effective_model = request_model(provider, model)
        effective_timeout = timeout or self.config.timeout_chat

        headers = {
            "Authorization": f"Bearer {provider.api_key}",
            "Content-Type": "application/json",
        }

        # Reasoning + GPT-5.x models reject the legacy `max_tokens` /
        # `temperature` params and require `max_completion_tokens`.
        _reasoning_models = ("o1", "o1-mini", "o1-preview", "o3-mini", "o3", "o4", "o4-mini")
        _gpt5_family = ("gpt-5", "gpt5")
        is_reasoning = any(effective_model.startswith(rm) for rm in _reasoning_models)
        is_gpt5 = any(effective_model.lower().startswith(rm) for rm in _gpt5_family)
        uses_completion_tokens = is_reasoning or is_gpt5

        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": messages,
            "store": self.config.store_api_calls,  # Privacy: never log API calls on provider side
        }
        if uses_completion_tokens:
            payload["max_completion_tokens"] = max_tokens
            # Both reasoning models and GPT-5.x reject custom temperature
            # (only the default value 1 is accepted). Omit the field to
            # let the server use its default.
            #
            # Reasoning effort: without it, GPT-5.x / o-series default to a
            # heavy reasoning budget that can consume the ENTIRE
            # max_completion_tokens on hidden reasoning and return EMPTY
            # content (observed on gpt-5 codegen: empty response → retries
            # exhausted → no code). Forwarding LLM_REASONING_EFFORT
            # (minimal|low|medium|high) makes the model fast and leaves
            # tokens for the actual answer. GPT-5.x accepts "minimal";
            # o-series accept low|medium|high.
            # "minimal" is GPT-5.x-only; o-series (o1/o3/o4) reject it with a
            # 400 — so gate it to the model family that accepts it.
            _effort = os.environ.get("LLM_REASONING_EFFORT", "").strip().lower()
            _allowed = (
                ("minimal", "low", "medium", "high") if is_gpt5
                else ("low", "medium", "high")
            )
            if _effort in _allowed:
                payload["reasoning_effort"] = _effort
        else:
            payload["temperature"] = temperature
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            # Forwarded structured-output directive — `{"type":
            # "json_object"}` for JSON-only mode or
            # `{"type": "json_schema", ...}` for strict schema mode
            # (OpenAI 2024+). Caller is responsible for the fallback
            # ladder when the active model rejects the kwarg.
            payload["response_format"] = response_format

        async def execute_openai_call() -> str:
            """Execute OpenAI API call."""
            import aiohttp

            from .errors import classify_http_status, parse_retry_after

            session = await self._get_aiohttp_session()
            async with session.post(
                f"{provider.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=effective_timeout),
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    choices = result.get("choices", [])
                    if not choices:
                        raise LLMProviderError(
                            "OpenAI API returned no choices",
                            category=ErrorCategory.TRANSIENT,
                        )
                    content: str = (
                        choices[0]
                        .get("message", {})
                        .get("content", "")
                    )
                    return content.strip()
                # Classify by status (C11): 400/401/403/422 are PERMANENT (no
                # retry, no health penalty); 429/5xx are TRANSIENT and honour
                # Retry-After.
                error_text = await response.text()
                category = classify_http_status(response.status)
                retry_after = parse_retry_after(response.headers.get("Retry-After"))
                raise LLMProviderError(
                    f"OpenAI API error: {response.status} - {error_text}",
                    category=category,
                    retry_after=retry_after,
                )

        try:
            result: str = await async_retry_llm_operation(execute_openai_call)
            return result
        except LLMProviderError:
            raise
        except Exception as e:
            logger.error(
                f"OpenAI API call failed: {get_actionable_error_message(e)}"
            )
            raise LLMProviderError(str(e)) from e

    async def _call_anthropic_provider(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        trace: Any | None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> str:
        """Call Anthropic API via the anthropic SDK (classifying retry — C11)."""
        from .errors import get_actionable_error_message
        from .retry import async_retry_llm_operation

        effective_model = request_model(provider, model)
        effective_timeout = timeout or self.config.timeout_chat

        # Anthropic uses a separate system param, not a system message in the list
        system_prompt = None
        user_messages = []
        for msg in messages:
            if msg.get("role") == "system":
                system_prompt = msg.get("content", "")
            else:
                user_messages.append(msg)

        async def execute_anthropic_call() -> str:
            import anthropic

            # Shared, cached SDK client (bounded pool). Apply the per-request
            # timeout via `with_options` (a cheap copy sharing the underlying
            # httpx pool) when the client supports it — not a fresh client per
            # attempt (C11).
            base_client = self._get_anthropic_client(provider.base_url, provider.api_key)
            client = (
                base_client.with_options(timeout=effective_timeout)
                if hasattr(base_client, "with_options")
                else base_client
            )
            kwargs: dict[str, Any] = {
                "model": effective_model,
                "messages": user_messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if system_prompt:
                # Prompt caching: mark the (stable) system prefix with
                # ``cache_control`` so Anthropic caches it server-side — repeat
                # calls with an identical prefix pay ~10% of input-token cost
                # (−90% input tokens). No-op below the model's
                # min-cacheable-tokens threshold (Anthropic simply ignores it),
                # so it is always safe. Per-provider by design: OpenAI-compat
                # providers auto-cache server-side, so this branch is
                # Anthropic-only. Opt out with ``LISABA_PROMPT_CACHE=0``.
                if os.environ.get("LISABA_PROMPT_CACHE", "1").strip().lower() in (
                    "1", "true", "yes", "on"
                ):
                    kwargs["system"] = [
                        {
                            "type": "text",
                            "text": system_prompt,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ]
                else:
                    kwargs["system"] = system_prompt

            # Reasoning effort (LLM_REASONING_EFFORT=low|medium|high|xhigh|max):
            # an effort level constrains temperature, so omit temperature when
            # one is set. Falls back to a plain call if the model rejects it.
            _effort = os.environ.get("LLM_REASONING_EFFORT", "").strip().lower()
            if _effort in ("low", "medium", "high", "xhigh", "max"):
                kwargs["output_config"] = {"effort": _effort}
                kwargs.pop("temperature", None)

            # NOTE: Anthropic does not log API request/response data by default
            # (their data retention policy differs from OpenAI). No store param needed.
            try:
                response = await client.messages.create(**kwargs)
            except anthropic.BadRequestError:
                # Newer models may DEPRECATE `temperature` and/or reject an
                # unsupported effort level — retry with neither set.
                kwargs.pop("output_config", None)
                kwargs.pop("temperature", None)
                try:
                    response = await client.messages.create(**kwargs)
                except Exception as exc:  # noqa: BLE001
                    raise _anthropic_error_to_llm(exc) from exc
            except Exception as exc:  # noqa: BLE001
                # Classify SDK errors so the retry helper retries only genuine
                # transient/overload/timeout failures, not 401/403/400 (C11).
                raise _anthropic_error_to_llm(exc) from exc

            # Extended-thinking models can return a ThinkingBlock before the
            # user-facing TextBlock. Tool-use and other non-text blocks also
            # have no ``text`` attribute, so select only actual text blocks.
            text_parts = [
                block.text
                for block in (response.content or [])
                if getattr(block, "type", None) == "text"
                and isinstance(getattr(block, "text", None), str)
            ]
            text = "".join(text_parts).strip()
            if not text:
                exhausted_reasoning_budget = response.stop_reason == "max_tokens"
                raise LLMProviderError(
                    (
                        "Anthropic API exhausted max_tokens before returning text"
                        if exhausted_reasoning_budget
                        else "Anthropic API returned no text content"
                    ),
                    category=(
                        ErrorCategory.PERMANENT
                        if exhausted_reasoning_budget
                        else ErrorCategory.TRANSIENT
                    ),
                )
            return text

        try:
            result: str = await async_retry_llm_operation(execute_anthropic_call)
            return result
        except LLMProviderError:
            raise
        except Exception as e:
            logger.error(
                f"Anthropic API call failed: {get_actionable_error_message(e)}"
            )
            raise LLMProviderError(str(e)) from e

    def get_provider_status(self) -> dict[str, Any]:
        """Get detailed status of all providers."""
        return {
            "active_provider": {
                "name": self.active_provider.name if self.active_provider else None,
                "type": self.active_provider.type if self.active_provider else None,
                "available": self.active_provider.available
                if self.active_provider
                else False,
            },
            "all_providers": [
                {
                    "name": p.name,
                    "type": p.type,
                    "available": p.available,
                    "priority": p.priority,
                    "response_time": p.response_time,
                }
                for p in self.providers
            ],
            "metrics": self.metrics,
        }

    def is_available(self) -> bool:
        """Check if any LLM provider is available."""
        return self.active_provider is not None and self.active_provider.available

    def _embedding_model(self) -> str:
        """The application's embedding model; none is a ConfigurationError."""
        chosen = (self.config.embedding_model or "").strip()
        if not chosen:
            raise ConfigurationError(
                "No embedding model: configure the application's model "
                "(LLMConfig.embedding_model / LLM_EMBEDDING_MODEL). lisaba never "
                "chooses a model."
            )
        return chosen

    async def create_embedding(self, text: str) -> list[float]:
        """
        Create an embedding for the given text using the active LLM provider.

        Uses tenacity-based retry with exponential backoff.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as a list of floats
        """
        await self._ensure_providers_detected()

        if not self.active_provider or self.active_provider.type != "openai":
            raise ValueError(
                "OpenAI provider required for creating embeddings "
                "(other providers pending implementation)"
            )

        from .errors import get_actionable_error_message
        from .retry import async_retry_llm_operation

        active = self.active_provider

        headers = {
            "Authorization": f"Bearer {active.api_key}",
            "Content-Type": "application/json",
        }

        payload: dict[str, Any] = {
            "input": text,
            "model": self._embedding_model(),
            "encoding_format": "float",
        }

        async def execute_embedding_call() -> list[float]:
            """Execute embedding API call."""
            import aiohttp

            session = await self._get_aiohttp_session()
            async with session.post(
                f"{active.base_url}/embeddings",
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self.config.timeout_embedding),
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    data = result.get("data", [])
                    if not data:
                        raise ValueError(
                            "No embedding data returned from OpenAI API"
                        )
                    embedding: list[float] = data[0].get(
                        "embedding", []
                    )
                    if not embedding:
                        raise ValueError(
                            "No embedding returned from OpenAI API"
                        )
                    return embedding
                # Classify by status (C11).
                error_text = await response.text()
                raise LLMProviderError(
                    f"OpenAI Embedding API error: {response.status} - {error_text}",
                    category=classify_http_status(response.status),
                    retry_after=parse_retry_after(response.headers.get("Retry-After")),
                )

        try:
            result: list[float] = await async_retry_llm_operation(
                execute_embedding_call
            )
            return result
        except LLMProviderError:
            raise
        except Exception as e:
            logger.error(
                f"Embedding creation failed: {get_actionable_error_message(e)}"
            )
            raise LLMProviderError(str(e)) from e

    async def generate_response(
        self,
        prompt: str,
        temperature: float | None = None,
        max_tokens: int = 150,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Generate a response for the given prompt.

        Args:
            prompt: The prompt to generate a response for
            temperature: Sampling temperature (default: config value)
            max_tokens: Maximum tokens to generate
            timeout: Optional timeout override in seconds
            **kwargs: Additional parameters for compatibility

        Returns:
            Generated response text
        """
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]

        return await self.chat_completion(
            messages=messages, temperature=temperature, max_tokens=max_tokens,
            timeout=timeout, **kwargs,
        )

    async def _call_openai_embedding_batch(
        self, texts: list[str]
    ) -> list[list[float]]:
        """Send all texts in a single OpenAI embedding API call.

        The OpenAI embeddings endpoint accepts a list of strings as ``input``,
        returning one embedding per input in a single round-trip.

        Args:
            texts: List of texts to embed in one batch.

        Returns:
            List of embedding vectors, one per input text, in the same order.
        """
        import aiohttp

        from .errors import get_actionable_error_message
        from .retry import async_retry_llm_operation

        active = self.active_provider
        if not active or active.type != "openai":
            raise ValueError("OpenAI provider required for batch embeddings")

        headers = {
            "Authorization": f"Bearer {active.api_key}",
            "Content-Type": "application/json",
        }

        payload: dict[str, Any] = {
            "input": texts,
            "model": self._embedding_model(),
            "encoding_format": "float",
        }

        async def execute_batch_call() -> list[list[float]]:
            session = await self._get_aiohttp_session()
            async with session.post(
                f"{active.base_url}/embeddings",
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self.config.timeout_embedding),
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    data = result.get("data", [])
                    if len(data) != len(texts):
                        raise ValueError(
                            f"Expected {len(texts)} embeddings, got {len(data)}"
                        )
                    # Sort by index to preserve input order
                    data.sort(key=lambda d: d.get("index", 0))
                    return [d["embedding"] for d in data]
                # Classify by status (C11).
                error_text = await response.text()
                raise LLMProviderError(
                    f"OpenAI Embedding API error: {response.status} - {error_text}",
                    category=classify_http_status(response.status),
                    retry_after=parse_retry_after(response.headers.get("Retry-After")),
                )

        try:
            result: list[list[float]] = await async_retry_llm_operation(execute_batch_call)
            return result
        except LLMProviderError:
            raise
        except Exception as e:
            logger.error(
                f"Batch embedding failed: {get_actionable_error_message(e)}"
            )
            raise LLMProviderError(str(e)) from e

    async def create_embeddings(self, texts: list[str]) -> list[list[float]]:
        """
        Create embeddings for multiple texts.

        Sends all texts in a single batch API call for efficiency.
        Falls back to sequential per-text calls if the batch request fails.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        await self._ensure_providers_detected()

        # Try batch call first (single API round-trip)
        try:
            return await self._call_openai_embedding_batch(texts)
        except Exception as batch_err:
            logger.warning(
                f"Batch embedding failed, falling back to sequential calls: {batch_err}"
            )

        # Fallback: sequential per-text calls
        embeddings: list[list[float]] = []
        for text in texts:
            embedding = await self.create_embedding(text)
            embeddings.append(embedding)
        return embeddings

    async def stream_chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int = 150,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream a chat completion from the active provider.

        This is the streaming counterpart of ``chat_completion`` and accepts
        the same ``messages`` format.  Prefer this over
        ``generate_streaming_response`` which requires a single prompt string.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            temperature: Sampling temperature (uses config default if None).
            max_tokens: Maximum tokens to generate.
            **kwargs: Extra parameters forwarded to the provider.

        Yields:
            Response text chunks as they arrive.
        """
        await self._ensure_providers_detected()

        if temperature is None:
            temperature = self.config.temperature

        provider = self.active_provider
        if not self.is_available() or provider is None:
            yield "I'm sorry, but I'm not available right now. Please try again later."
            return
        _refuse_tier(kwargs)
        model = request_model(provider, kwargs.get("model"))

        try:
            if provider.type == "local":
                async for chunk in self._stream_local_provider(
                    provider, messages, temperature, max_tokens, model
                ):
                    yield chunk
            elif provider.type == "openai":
                async for chunk in self._stream_openai_provider(
                    provider, messages, temperature, max_tokens, model
                ):
                    yield chunk
            else:
                # Fallback to non-streaming
                response = await self.chat_completion(messages, temperature, max_tokens, model=model)
                for word in response.split():
                    yield word + " "
                    await asyncio.sleep(0.01)
        except Exception as e:
            logger.error(f"stream_chat_completion failed: {e}")
            yield f"I apologize, but I encountered an error: {str(e)}"

    async def generate_streaming_response(
        self,
        prompt: str,
        context: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 150,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """
        Generate a streaming response for the given prompt.

        Args:
            prompt: The prompt to generate a response for
            context: Additional context (optional)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters

        Yields:
            Response chunks as they are generated
        """
        await self._ensure_providers_detected()

        provider = self.active_provider
        if not self.is_available() or provider is None:
            yield "I'm sorry, but I'm not available right now. Please try again later."
            return
        _refuse_tier(kwargs)
        model = request_model(provider, kwargs.get("model"))

        try:
            # Convert prompt to messages format
            messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]

            # Add context if provided
            if context and context.get("conversation_history"):
                history_messages: list[dict[str, str]] = []
                for entry in context["conversation_history"][-self.config.max_context_history:]:
                    if entry.get("user"):
                        history_messages.append(
                            {"role": "user", "content": entry["user"]}
                        )
                    if entry.get("assistant"):
                        history_messages.append(
                            {"role": "assistant", "content": entry["assistant"]}
                        )

                # Insert history before current message
                messages = history_messages + messages

            # Use the active provider for streaming
            if provider.type == "local":
                async for chunk in self._stream_local_provider(
                    provider, messages, temperature, max_tokens, model
                ):
                    yield chunk
            elif provider.type == "openai":
                async for chunk in self._stream_openai_provider(
                    provider, messages, temperature, max_tokens, model
                ):
                    yield chunk
            else:
                # Fallback to non-streaming
                response = await self.chat_completion(messages, temperature, max_tokens, model=model)
                # Simulate streaming by yielding words
                words = response.split()
                for word in words:
                    yield word + " "
                    await asyncio.sleep(0.01)

        except Exception as e:
            logger.error(f"Streaming response failed: {e}")
            yield f"I apologize, but I encountered an error: {str(e)}"

    async def _stream_local_provider(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        model: str,
    ) -> AsyncIterator[str]:
        """Stream response from local LLM provider."""
        try:
            parsed_port = urlparse(provider.base_url).port

            if parsed_port == 8080:
                # llama-server with streaming
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": True,
                    "store": self.config.store_api_calls,  # Privacy: never log API calls on provider side
                }

                import aiohttp

                session = await self._get_aiohttp_session()
                async with session.post(
                    f"{provider.base_url}/v1/chat/completions",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=self.config.timeout_streaming),
                ) as response:
                    if response.status == 200:
                        chunk_count = 0
                        async for raw_line in response.content:
                            decoded_line = raw_line.decode("utf-8").strip()
                            if decoded_line.startswith("data: "):
                                data = decoded_line[6:]  # Remove 'data: ' prefix
                                if data == "[DONE]":
                                    break
                                try:
                                    chunk_data = json.loads(data)
                                    content: str = (
                                        chunk_data.get("choices", [{}])[0]
                                        .get("delta", {})
                                        .get("content", "")
                                    )
                                    if content:
                                        chunk_count += 1
                                        if chunk_count > MAX_STREAM_CHUNKS:
                                            logger.warning(
                                                f"Local streaming exceeded {MAX_STREAM_CHUNKS} chunks, stopping"
                                            )
                                            break
                                        yield content
                                except json.JSONDecodeError:
                                    continue
                    else:
                        # Fallback to non-streaming
                        response_text = await self._call_local_provider(
                            provider, messages, temperature, max_tokens, None, model=model
                        )
                        words = response_text.split()
                        for word in words:
                            yield word + " "
                            await asyncio.sleep(0.01)
            else:
                # Ollama or other local provider - fallback to simulated streaming
                response_text = await self._call_local_provider(
                    provider, messages, temperature, max_tokens, None, model=model
                )
                words = response_text.split()
                for word in words:
                    yield word + " "
                    await asyncio.sleep(0.01)

        except Exception as e:
            logger.error(f"Local streaming failed: {e}")
            # Fallback to word-by-word streaming
            try:
                response_text = await self._call_local_provider(
                    provider, messages, temperature, max_tokens, None, model=model
                )
                words = response_text.split()
                for word in words:
                    yield word + " "
                    await asyncio.sleep(0.01)
            except Exception as fallback_error:
                yield f"Error: {str(fallback_error)}"

    async def _stream_openai_provider(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        model: str,
    ) -> AsyncIterator[str]:
        """Stream response from OpenAI provider."""
        try:
            headers = {
                "Authorization": f"Bearer {provider.api_key}",
                "Content-Type": "application/json",
            }

            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
                "store": self.config.store_api_calls,  # Privacy: never log API calls on provider side
            }

            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{provider.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=self.config.timeout_streaming),
                ) as response:
                    if response.status == 200:
                        chunk_count = 0
                        async for raw_line in response.content:
                            decoded_line = raw_line.decode("utf-8").strip()
                            if decoded_line.startswith("data: "):
                                data = decoded_line[6:]  # Remove 'data: ' prefix
                                if data == "[DONE]":
                                    break
                                try:
                                    chunk_data = json.loads(data)
                                    content: str = (
                                        chunk_data.get("choices", [{}])[0]
                                        .get("delta", {})
                                        .get("content", "")
                                    )
                                    if content:
                                        chunk_count += 1
                                        if chunk_count > MAX_STREAM_CHUNKS:
                                            logger.warning(
                                                f"OpenAI streaming exceeded {MAX_STREAM_CHUNKS} chunks, stopping"
                                            )
                                            break
                                        yield content
                                except json.JSONDecodeError:
                                    continue
                    else:
                        # Fallback to non-streaming
                        response_text = await self._call_openai_provider(
                            provider, messages, temperature, max_tokens, None, model=model
                        )
                        words = response_text.split()
                        for word in words:
                            yield word + " "
                            await asyncio.sleep(0.01)

        except Exception as e:
            logger.error(f"OpenAI streaming failed: {e}")
            # Fallback to word-by-word streaming
            try:
                response_text = await self._call_openai_provider(
                    provider, messages, temperature, max_tokens, None, model=model
                )
                words = response_text.split()
                for word in words:
                    yield word + " "
                    await asyncio.sleep(0.01)
            except Exception as fallback_error:
                yield f"Error: {str(fallback_error)}"
