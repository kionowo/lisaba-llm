"""BYOK: an explicit per-instance api_key/provider override wins over LLM_* env
in provider detection, so a per-tenant LLMService never depends on the shared
process environment."""

from lisaba_llm.llm_service import LLMService


def test_api_key_override_beats_env(monkeypatch):
    # Shared/platform env key present — the override must win.
    monkeypatch.setenv("LLM_API_KEY", "sk-PLATFORM")
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    added = []
    monkeypatch.setattr(LLMService, "_add_provider", lambda self, p, k: added.append((p, k)))

    LLMService(api_key_override="sk-ant-TENANT", provider_override="anthropic")

    assert ("anthropic", "sk-ant-TENANT") in added
    assert all(k != "sk-PLATFORM" for _, k in added)


def test_no_override_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-PLATFORM")
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    added = []
    monkeypatch.setattr(LLMService, "_add_provider", lambda self, p, k: added.append((p, k)))

    LLMService()

    assert ("openai", "sk-PLATFORM") in added
