import os
from unittest.mock import patch

import pytest

from lisaba_llm import LLMService


@pytest.mark.asyncio
async def test_llm_service_init_and_status():
    svc = LLMService()
    status = svc.get_provider_status()
    assert isinstance(status, dict)
    assert "all_providers" in status

    # Only attempt a tiny completion if a provider is actually available.
    # ``is_available`` checks credential presence, not validity — a dummy/expired
    # key still passes this gate and the call fails 401.  Treat that as "no
    # working provider" and skip rather than fail.
    if not svc.is_available():
        pytest.skip("No LLM providers available; init OK.")
    try:
        resp = await svc.chat_completion(
            messages=[{"role": "user", "content": "Say hi"}],
            max_tokens=5,
            temperature=0.1,
        )
    except Exception as exc:
        pytest.skip(f"LLM provider configured but unreachable: {exc}")
    assert isinstance(resp, str)


def test_anthropic_detected_and_selected_when_only_provider():
    """Anthropic should be detected, marked available, and selected as the active
    provider when its API key is the only credential present.

    The current ``LLMService`` registry exposes Anthropic as a fully supported
    provider via ``_call_anthropic_provider`` (using the ``anthropic`` SDK), and
    ``_detect_online_providers`` auto-detects the ``sk-ant-`` key prefix.
    """
    pytest.importorskip("anthropic")

    # Patch load_dotenv inside the llm_service module to prevent .env files
    # from injecting other provider keys.
    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "sk-ant-test-key-12345"},
            clear=True,
        ):
            service = LLMService()

            # Anthropic should be detected from the key prefix and registered.
            anthropic_providers = [p for p in service.providers if p.type == "anthropic"]
            assert len(anthropic_providers) == 1, "Anthropic provider should be detected"

            anthropic_provider = anthropic_providers[0]
            assert anthropic_provider.available is True, (
                "Anthropic provider should be marked available — it is implemented "
                "via _call_anthropic_provider in the current LLMService"
            )
            assert anthropic_provider.api_key == "sk-ant-test-key-12345"

            # And it should be promoted to the active provider.
            assert service.active_provider is not None, (
                "Active provider should be selected when Anthropic credentials are present"
            )
            assert service.active_provider.type == "anthropic"

            # Health snapshot should agree.
            health = service.get_provider_status()
            available_providers = [p for p in health["all_providers"] if p["available"]]
            assert len(available_providers) == 1
            assert available_providers[0]["type"] == "anthropic"


def test_explicit_llm_provider_selects_supported_provider():
    """Setting LLM_PROVIDER explicitly should select that registry entry."""
    pytest.importorskip("openai")

    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "sk-test-openai-key",
                "LLM_PROVIDER": "openai",
            },
            clear=True,
        ):
            service = LLMService()

            openai_providers = [p for p in service.providers if p.type == "openai"]
            assert len(openai_providers) == 1
            assert openai_providers[0].available is True
            assert service.active_provider is not None
            assert service.active_provider.type == "openai"


def test_zai_glm_provider_wired_with_correct_base_url_and_model():
    """LLM_PROVIDER=zai should select the z.ai (GLM) registry entry.

    z.ai is OpenAI-compatible, so the provider ``type`` is ``openai`` while the
    client is pointed at the z.ai base URL. The model is the application's.
    """
    pytest.importorskip("openai")

    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "zai-test-key",
                "LLM_PROVIDER": "zai",
                "LLM_MODEL": "glm-4.6",
            },
            clear=True,
        ):
            service = LLMService()

            assert service.active_provider is not None
            assert service.active_provider.type == "openai"
            assert service.active_provider.base_url == "https://api.z.ai/api/paas/v4"
            assert service.active_provider.model == "glm-4.6"


def test_moonshot_kimi_provider_available_in_registry():
    """Moonshot (Kimi) ships in the registry and is selectable via LLM_PROVIDER."""
    pytest.importorskip("openai")

    assert "moonshot" in LLMService._PROVIDER_REGISTRY
    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "moonshot-test-key",
                "LLM_PROVIDER": "moonshot",
            },
            clear=True,
        ):
            service = LLMService()

            assert service.active_provider is not None
            assert service.active_provider.base_url == "https://api.moonshot.cn/v1"


def test_llm_base_url_override_points_provider_at_alternate_endpoint():
    """LLM_BASE_URL overrides the registry endpoint (e.g. z.ai China platform)."""
    pytest.importorskip("openai")

    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "zai-test-key",
                "LLM_PROVIDER": "zai",
                "LLM_BASE_URL": "https://open.bigmodel.cn/api/paas/v4",
            },
            clear=True,
        ):
            service = LLMService()

            assert service.active_provider is not None
            assert service.active_provider.base_url == "https://open.bigmodel.cn/api/paas/v4"


def test_unknown_explicit_provider_registers_nothing():
    """An unsupported LLM_PROVIDER should result in no provider being added."""
    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "sk-test-key",
                "LLM_PROVIDER": "definitely-not-a-real-provider",
            },
            clear=True,
        ):
            service = LLMService()
            assert service.providers == []
            assert service.active_provider is None


def test_llm_api_flavor_routes_zai_through_anthropic_native_path():
    """LLM_API_FLAVOR=anthropic + LLM_BASE_URL drives an OpenAI-compatible
    provider (z.ai GLM) through the native Anthropic wire protocol."""
    pytest.importorskip("anthropic")

    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "zai-test-key",
                "LLM_PROVIDER": "zai",
                "LLM_API_FLAVOR": "anthropic",
                "LLM_BASE_URL": "https://api.z.ai/api/anthropic",
            },
            clear=True,
        ):
            service = LLMService()
            assert service.active_provider is not None
            assert service.active_provider.type == "anthropic"
            assert service.active_provider.base_url == "https://api.z.ai/api/anthropic"


def test_the_registry_holds_no_model():
    """The model is the application's choice: lisaba ships none (2026-12-20).

    No registry default, no capability tiers, no list of recognized models,
    and no catalog to pick from.
    """
    for name, info in LLMService._PROVIDER_REGISTRY.items():
        assert not {"default_model", "model_tiers", "known_models"} & set(info), name
        assert not any("model" in key for key in info), (name, sorted(info))
    for gone in ("model_catalog", "MODEL_TIERS", "DEFAULT_TIER"):
        assert not hasattr(LLMService, gone), gone


def test_the_application_model_is_the_providers_model_and_not_its_name():
    pytest.importorskip("openai")

    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(os.environ, {"LLM_API_KEY": "zai-test-key", "LLM_PROVIDER": "zai"},
                        clear=True):
            p = LLMService().active_provider
            assert p is not None and p.model is None
            assert p.name == "Zai"
        with patch.dict(os.environ, {"LLM_API_KEY": "zai-test-key", "LLM_PROVIDER": "zai",
                                     "LLM_MODEL": "glm-5.2"}, clear=True):
            p = LLMService().active_provider
            assert p.model == "glm-5.2"
            assert "glm" not in p.name  # a name showing a model read as every call's


def _openai_service(env: dict[str, str]) -> LLMService:
    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(os.environ, {"LLM_API_KEY": "zai-test-key", "LLM_PROVIDER": "zai", **env},
                        clear=True):
            return LLMService()


def test_a_request_with_no_model_is_refused_before_any_call():
    pytest.importorskip("openai")
    import asyncio

    from lisaba_llm.errors import ConfigurationError

    service = _openai_service({})

    async def must_not_run(*_a, **_k):
        raise AssertionError("a provider was called with a model lisaba chose")

    with patch.object(service, "_call_openai_provider", side_effect=must_not_run):
        with pytest.raises(ConfigurationError) as refused:
            asyncio.run(service.chat_completion(messages=[{"role": "user", "content": "hi"}]))
    assert "LLM_MODEL" in str(refused.value)


@pytest.mark.parametrize(("env", "named", "sent"), [
    ({}, "glm-5.2", "glm-5.2"),
    ({"LLM_MODEL": "glm-4.6"}, None, "glm-4.6"),
    ({"LLM_MODEL": "glm-4.6"}, "glm-5.2", "glm-5.2"),
])
def test_the_request_or_application_model_is_sent(env, named, sent):
    pytest.importorskip("openai")
    import asyncio

    service = _openai_service(env)
    seen: list[str] = []

    async def capture(provider, messages, temperature, max_tokens, trace,
                      model=None, timeout=None, response_format=None):
        seen.append(model)
        return "ok"

    with patch.object(service, "_call_openai_provider", side_effect=capture):
        out = asyncio.run(service.chat_completion(
            messages=[{"role": "user", "content": "hi"}], model=named))
    assert out == "ok"
    assert seen == [sent]


def test_an_unavailable_model_is_never_replaced_by_another():
    """A geo-blocked model fails: lisaba does not run a model nobody named."""
    pytest.importorskip("openai")
    import asyncio

    from lisaba_llm.errors import LLMProviderError, ServiceError

    service = _openai_service({"LLM_MODEL": "glm-5.2"})
    seen: list[str] = []

    async def blocked(provider, messages, temperature, max_tokens, trace,
                      model=None, timeout=None, response_format=None):
        seen.append(model)
        raise LLMProviderError("Country, region, or territory not supported")

    with patch.object(service, "_call_openai_provider", side_effect=blocked):
        with pytest.raises(ServiceError):
            asyncio.run(service.chat_completion(messages=[{"role": "user", "content": "hi"}]))
    assert seen == ["glm-5.2"]


def test_a_tier_is_refused():
    pytest.importorskip("openai")
    import asyncio

    from lisaba_llm.errors import ConfigurationError

    service = _openai_service({"LLM_MODEL": "glm-5.2"})
    with pytest.raises(ConfigurationError):
        asyncio.run(service.chat_completion(
            messages=[{"role": "user", "content": "hi"}], tier="deep"))


def test_a_local_server_runs_the_application_model():
    import asyncio

    from lisaba_llm.llm_service import LLMConfig

    for configured in ("llama-3.3-70b", None):
        service = LLMService(config=LLMConfig(model=configured))
        seen: list = []

        async def capture(*, name, base_url, model, health_endpoint, priority):
            seen.append(model)
            return None

        with patch.object(service, "_test_local_server_async", side_effect=capture):
            asyncio.run(service._detect_local_providers())
        assert seen == [configured, configured]


def test_streaming_with_no_model_is_refused():
    pytest.importorskip("openai")
    import asyncio

    from lisaba_llm.errors import ConfigurationError

    service = _openai_service({})

    async def first_chunk():
        async for chunk in service.stream_chat_completion([{"role": "user", "content": "hi"}]):
            return chunk

    with pytest.raises(ConfigurationError):
        asyncio.run(first_chunk())


def _anthropic_capture_client(captured: dict):
    """A fake ``anthropic.AsyncAnthropic`` that records messages.create kwargs."""
    from unittest.mock import MagicMock

    class _Resp:
        content = [MagicMock(type="text", text="ok")]

    class _Client:
        def __init__(self, *a, **k):
            self.messages = MagicMock()

            async def _create(**kwargs):
                captured.update(kwargs)
                return _Resp()

            self.messages.create = _create

    return _Client


def test_anthropic_prompt_cache_marks_system_block():
    """The stable system prefix is sent as a ``cache_control=ephemeral`` block so
    Anthropic caches it server-side (−90% input tokens on repeated prefixes)."""
    import asyncio
    pytest.importorskip("anthropic")
    import anthropic

    captured: dict = {}
    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test", "LLM_MODEL": "claude-test"}, clear=True):
            service = LLMService()
            provider = next(p for p in service.providers if p.type == "anthropic")
            with patch.object(anthropic, "AsyncAnthropic", _anthropic_capture_client(captured)):
                out = asyncio.run(service._call_anthropic_provider(
                    provider,
                    [{"role": "system", "content": "STABLE SYSTEM PREFIX"},
                     {"role": "user", "content": "hi"}],
                    temperature=0.0, max_tokens=10, trace=None,
                ))

    assert out == "ok"
    sys_kw = captured.get("system")
    assert isinstance(sys_kw, list), "system must be a block list for caching"
    assert sys_kw[0]["text"] == "STABLE SYSTEM PREFIX"
    assert sys_kw[0]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_response_skips_thinking_blocks_and_collects_text():
    """Reasoning blocks may precede the text answer and have no ``text`` field."""
    import asyncio
    from types import SimpleNamespace

    pytest.importorskip("anthropic")
    import anthropic

    class _Resp:
        content = [
            SimpleNamespace(type="thinking", thinking="private reasoning"),
            SimpleNamespace(type="text", text="  hello "),
            SimpleNamespace(type="tool_use", id="tool-1", name="ignored"),
            SimpleNamespace(type="text", text="world  "),
        ]

    class _Client:
        def __init__(self, *a, **k):
            self.messages = SimpleNamespace(create=self._create)

        async def _create(self, **kwargs):
            return _Resp()

    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test", "LLM_MODEL": "claude-test"}, clear=True):
            service = LLMService()
            provider = next(p for p in service.providers if p.type == "anthropic")
            with patch.object(anthropic, "AsyncAnthropic", _Client):
                out = asyncio.run(service._call_anthropic_provider(
                    provider,
                    [{"role": "user", "content": "hi"}],
                    temperature=0.0, max_tokens=10, trace=None,
                ))

    assert out == "hello world"


def test_anthropic_reasoning_budget_exhaustion_is_not_retried():
    """A max_tokens-only reasoning response is a caller budget issue, not a
    provider outage, and retrying the identical request cannot help."""
    import asyncio
    from types import SimpleNamespace

    pytest.importorskip("anthropic")
    import anthropic
    from lisaba_llm.llm_service import ErrorCategory, LLMProviderError

    class _Resp:
        content = [SimpleNamespace(type="thinking", thinking="private reasoning")]
        stop_reason = "max_tokens"

    calls = 0

    class _Client:
        def __init__(self, *a, **k):
            self.messages = SimpleNamespace(create=self._create)

        async def _create(self, **kwargs):
            nonlocal calls
            calls += 1
            return _Resp()

    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test", "LLM_MODEL": "claude-test"}, clear=True):
            service = LLMService()
            provider = next(p for p in service.providers if p.type == "anthropic")
            with patch.object(anthropic, "AsyncAnthropic", _Client):
                try:
                    asyncio.run(service._call_anthropic_provider(
                        provider,
                        [{"role": "user", "content": "hi"}],
                        temperature=0.0, max_tokens=10, trace=None,
                    ))
                except LLMProviderError as exc:
                    assert exc.category == ErrorCategory.PERMANENT
                    assert "max_tokens" in str(exc)
                else:
                    raise AssertionError("reasoning-only response should be rejected")
    assert calls == 1


def test_anthropic_prompt_cache_optout_plain_string():
    """``LISABA_PROMPT_CACHE=0`` → system sent as a plain string (no cache_control)."""
    import asyncio
    pytest.importorskip("anthropic")
    import anthropic

    captured: dict = {}
    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "sk-ant-test", "LLM_MODEL": "claude-test", "LISABA_PROMPT_CACHE": "0"},
            clear=True,
        ):
            service = LLMService()
            provider = next(p for p in service.providers if p.type == "anthropic")
            with patch.object(anthropic, "AsyncAnthropic", _anthropic_capture_client(captured)):
                asyncio.run(service._call_anthropic_provider(
                    provider,
                    [{"role": "system", "content": "S"},
                     {"role": "user", "content": "u"}],
                    temperature=0.0, max_tokens=10, trace=None,
                ))

    assert captured.get("system") == "S"


def test_anthropic_reasoning_effort_sets_output_config():
    """LLM_REASONING_EFFORT → output_config={'effort': ...} and temperature dropped."""
    import asyncio
    pytest.importorskip("anthropic")
    import anthropic

    captured: dict = {}
    with patch("lisaba_llm.llm_service.load_dotenv"):
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "sk-ant-test", "LLM_MODEL": "claude-test", "LLM_REASONING_EFFORT": "high"},
            clear=True,
        ):
            service = LLMService()
            provider = next(p for p in service.providers if p.type == "anthropic")
            with patch.object(anthropic, "AsyncAnthropic", _anthropic_capture_client(captured)):
                asyncio.run(service._call_anthropic_provider(
                    provider,
                    [{"role": "system", "content": "S"},
                     {"role": "user", "content": "u"}],
                    temperature=0.2, max_tokens=10, trace=None,
                ))

    assert captured.get("output_config") == {"effort": "high"}
    assert "temperature" not in captured


# ── C6: local completion + streaming reuse the shared aiohttp session ─────────

from types import SimpleNamespace  # noqa: E402


class _FakeResp:
    def __init__(self, *, status=200, json_data=None, sse_lines=None):
        self.status = status
        self._json = json_data or {}
        self._sse = sse_lines or []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        return self._json

    async def text(self):
        return "err"

    @property
    def content(self):
        async def _gen():
            for line in self._sse:
                yield line
        return _gen()


class _FakeSession:
    def __init__(self, resp_factory):
        self.calls = 0
        self.closed = False
        self._factory = resp_factory

    def post(self, *a, **k):
        self.calls += 1
        return self._factory()


def _local_provider():
    return SimpleNamespace(base_url="http://127.0.0.1:8080", model="local-m", api_key=None)


@pytest.mark.asyncio
async def test_local_completion_and_stream_reuse_one_session(monkeypatch):
    import aiohttp

    svc = LLMService()
    completion_json = {"choices": [{"message": {"content": " hello "}}]}
    sse = [
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n',
        b"data: [DONE]\n",
    ]

    def factory():
        # First two calls are completions, later ones streams — the fake just
        # returns a response usable for both shapes.
        return _FakeResp(json_data=completion_json, sse_lines=sse)

    session = _FakeSession(factory)

    async def _get():
        return session

    monkeypatch.setattr(svc, "_get_aiohttp_session", _get)
    # Any fresh ClientSession creation on the local path is now a regression.
    def _boom(*a, **k):
        raise AssertionError("local path created a fresh aiohttp.ClientSession")
    monkeypatch.setattr(aiohttp, "ClientSession", _boom)

    provider = _local_provider()
    msgs = [{"role": "user", "content": "hi"}]

    out1 = await svc._call_local_provider(provider, msgs, 0.0, 8, None)
    out2 = await svc._call_local_provider(provider, msgs, 0.0, 8, None)
    assert out1 == "hello" and out2 == "hello"
    assert session.calls == 2, "both local completions reused the one session"

    chunks = [c async for c in svc._stream_local_provider(provider, msgs, 0.0, 8, "local-m")]
    assert "".join(chunks) == "hi"
    assert session.calls == 3, "the local stream reused the same session"


@pytest.mark.asyncio
async def test_close_releases_shared_session():
    svc = LLMService()
    s1 = await svc._get_aiohttp_session()
    assert not s1.closed
    await svc.close()
    assert s1.closed
    assert svc._aiohttp_session is None


def test_generate_streaming_response_with_no_model_is_refused():
    pytest.importorskip("openai")
    import asyncio

    from lisaba_llm.errors import ConfigurationError

    service = _openai_service({})

    async def first_chunk():
        async for chunk in service.generate_streaming_response("hi"):
            return chunk

    with pytest.raises(ConfigurationError):
        asyncio.run(first_chunk())


@pytest.mark.parametrize("stream", ["stream_chat_completion", "generate_streaming_response"])
def test_streaming_refuses_a_tier(stream):
    pytest.importorskip("openai")
    import asyncio

    from lisaba_llm.errors import ConfigurationError

    service = _openai_service({"LLM_MODEL": "glm-5.2"})
    first = [{"role": "user", "content": "hi"}] if stream == "stream_chat_completion" else "hi"

    async def first_chunk():
        async for chunk in getattr(service, stream)(first, tier="deep"):
            return chunk

    with pytest.raises(ConfigurationError):
        asyncio.run(first_chunk())


@pytest.mark.parametrize("kwargs", [{}, {"tier": "deep"}])
def test_a_configuration_refusal_counts_once_and_penalizes_no_provider(kwargs):
    pytest.importorskip("openai")
    import asyncio

    from lisaba_llm.errors import ConfigurationError

    service = _openai_service({} if not kwargs else {"LLM_MODEL": "glm-5.2"})
    with pytest.raises(ConfigurationError):
        asyncio.run(service.chat_completion(
            messages=[{"role": "user", "content": "hi"}], **kwargs))
    assert service.metrics["total_requests"] == 1
    assert service.metrics["failed_requests"] == 1
    assert service.metrics["fallback_count"] == 0
    assert service._provider_health == {}
