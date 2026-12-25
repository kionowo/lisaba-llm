"""C11: LLM retry error-classification, Retry-After, shared session, health.

Drives ``_call_openai_provider`` against a fake aiohttp session so we can assert
call counts per HTTP status without a live provider, plus the provider-health
gating and shared-client lifecycle.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from lisaba_llm.errors import (
    ErrorCategory,
    LLMProviderError,
    classify_http_status,
    parse_retry_after,
)
from lisaba_llm.llm_service import LLMService


class _FakeResp:
    def __init__(self, status, *, json_data=None, text="err", headers=None, raise_on_enter=None):
        self.status = status
        self._json = json_data or {}
        self._text = text
        self.headers = headers or {}
        self._raise = raise_on_enter

    async def __aenter__(self):
        if self._raise is not None:
            raise self._raise
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        return self._json

    async def text(self):
        return self._text


class _FakeSession:
    """Counts .post() calls; returns queued responses (last repeats)."""

    def __init__(self, responses):
        self.calls = 0
        self._responses = responses
        self.closed = False

    def post(self, *a, **k):
        resp = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return resp


def _provider():
    return SimpleNamespace(
        base_url="http://fake.local/v1",
        api_key="sk-fake",
        model="gpt-x",
        name="openai",
        type="openai",
    )


async def _run_openai(svc, session):
    async def _get():
        return session

    svc._get_aiohttp_session = _get  # type: ignore[method-assign]
    return await svc._call_openai_provider(
        _provider(), [{"role": "user", "content": "hi"}], 0.0, 16, None
    )


# ── classify_http_status / parse_retry_after ─────────────────────────────────


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_client_errors_are_permanent(status):
    assert classify_http_status(status) == ErrorCategory.PERMANENT


@pytest.mark.parametrize("status", [408, 409, 429, 500, 503])
def test_rate_limit_and_server_errors_are_transient(status):
    assert classify_http_status(status) == ErrorCategory.TRANSIENT


def test_parse_retry_after():
    assert parse_retry_after("5") == 5.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("garbage") is None
    assert parse_retry_after("-3") is None
    assert parse_retry_after("99999") == 120.0  # clamped


# ── call counts per status ───────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403])
async def test_permanent_status_not_retried(status):
    svc = LLMService()
    session = _FakeSession([_FakeResp(status)])
    with patch("lisaba_llm.retry.asyncio.sleep", new=AsyncMock()):
        with pytest.raises(LLMProviderError):
            await _run_openai(svc, session)
    assert session.calls == 1, f"HTTP {status} must NOT be retried"
    await svc.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500])
async def test_transient_status_retried(status):
    svc = LLMService()
    session = _FakeSession([_FakeResp(status)])
    with patch("lisaba_llm.retry.asyncio.sleep", new=AsyncMock()):
        with pytest.raises(LLMProviderError):
            await _run_openai(svc, session)
    assert session.calls == 3, f"HTTP {status} must be retried to max_retries"
    await svc.close()


@pytest.mark.asyncio
async def test_timeout_is_retried():
    svc = LLMService()
    session = _FakeSession([_FakeResp(200, raise_on_enter=asyncio.TimeoutError())])
    with patch("lisaba_llm.retry.asyncio.sleep", new=AsyncMock()):
        with pytest.raises(Exception):
            await _run_openai(svc, session)
    assert session.calls == 3, "timeouts must be retried"
    await svc.close()


@pytest.mark.asyncio
async def test_retry_after_is_honoured():
    svc = LLMService()
    session = _FakeSession([_FakeResp(429, headers={"Retry-After": "7"})])
    sleeps: list[float] = []

    async def _record(d):
        sleeps.append(d)

    with patch("lisaba_llm.retry.asyncio.sleep", new=_record):
        with pytest.raises(LLMProviderError):
            await _run_openai(svc, session)
    # Every backoff must be at least the server-advised 7s.
    assert sleeps and all(d >= 7.0 for d in sleeps), sleeps
    await svc.close()


# ── success ──────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_success_returns_content_single_call():
    svc = LLMService()
    ok = _FakeResp(200, json_data={"choices": [{"message": {"content": " hello "}}]})
    session = _FakeSession([ok])
    out = await _run_openai(svc, session)
    assert out == "hello"
    assert session.calls == 1
    await svc.close()


# ── provider-health gating ───────────────────────────────────────────────────


def test_health_penalized_only_for_availability_errors():
    permanent = LLMProviderError("401", category=ErrorCategory.PERMANENT)
    transient = LLMProviderError("503", category=ErrorCategory.TRANSIENT)
    assert LLMService._penalizes_provider_health(permanent) is False
    assert LLMService._penalizes_provider_health(transient) is True
    assert LLMService._penalizes_provider_health(asyncio.TimeoutError()) is True


# ── shared client lifecycle ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_shared_session_reused_and_closed():
    svc = LLMService()
    s1 = await svc._get_aiohttp_session()
    s2 = await svc._get_aiohttp_session()
    assert s1 is s2, "one shared session must be reused"
    assert not s1.closed
    await svc.close()
    assert s1.closed
    assert svc._aiohttp_session is None
