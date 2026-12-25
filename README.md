# lisaba-llm

A provider-agnostic LLM service: chat, streaming and embeddings over twelve
hosted providers and local servers, with fallback, retry and error
classification. The application names every model; the library chooses none.

```bash
pip install lisaba-llm
```

Python 3.12, 3.13 and 3.14.

## Example

Calling a model needs a provider: an API key and a model name.

```python
# Needs a provider: LLM_API_KEY and LLM_MODEL in the environment.
import asyncio

from lisaba_llm import LLMService


async def main():
    service = await LLMService.create()
    try:
        answer = await service.chat_completion(
            [{"role": "user", "content": "Say hello in French."}], max_tokens=20
        )
        print(answer)
        async for chunk in service.stream_chat_completion(
            [{"role": "user", "content": "Count to five."}]
        ):
            print(chunk, end="")
    finally:
        await service.close()


asyncio.run(main())
```

The provider is chosen from the key, without any network call:

```python
from lisaba_llm import LLMConfig, LLMService

service = LLMService(LLMConfig(model="claude-sonnet-4-5"), api_key_override="sk-ant-example")
print(service.active_provider.type)   # anthropic
print(service.active_provider.model)  # claude-sonnet-4-5
```

Errors carry a category that says whether to retry:

```python
from lisaba_llm import ErrorCategory, LLMProviderError, is_transient_error

error = LLMProviderError("rate limited", category=ErrorCategory.TRANSIENT, retry_after=2.0)
print(is_transient_error(error))   # True
print(error)                       # LLM_PROVIDER_ERROR: rate limited
```

## Providers

| `LLM_PROVIDER` | Called through | Recognised from the key |
|---|---|---|
| `openai` | OpenAI-compatible HTTP | `sk-` |
| `anthropic` | the Anthropic SDK | `sk-ant-` |
| `google` | OpenAI-compatible HTTP | `AIza` |
| `xai` | OpenAI-compatible HTTP | `xai-` |
| `nvidia` | OpenAI-compatible HTTP | `nvapi-` |
| `mistral`, `alibaba`, `deepseek`, `meta`, `moonshot`, `zai`, `minimax` | OpenAI-compatible HTTP | no: set `LLM_PROVIDER` |

Local servers are looked for on the first request, or by
`await LLMService.create()`: llama-server on `localhost:8080` and Ollama on
`localhost:11434`. A local server runs the configured model too.

## Configuration

`LLMService()` reads the environment, after loading `.env`, `.env.local` and
`.env.local-llm` from the working directory (a variable already set wins).
`LLMConfig` fields override the `LLM_*` defaults below, and
`LLMService(api_key_override=..., provider_override=...)` binds one instance to
a key without touching the environment.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | — | The provider's key; `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` if unset |
| `LLM_PROVIDER` | from the key | One of the providers above |
| `LLM_MODEL` | — | The model for requests that name none; with neither, `ConfigurationError` |
| `LLM_EMBEDDING_MODEL` | — | The embedding model; without it, an embedding call raises `ConfigurationError` |
| `LLM_BASE_URL` | the provider's | Another endpoint for the provider (regional, self-hosted) |
| `LLM_API_FLAVOR` | the provider's | `openai` or `anthropic`: the wire protocol to speak to that endpoint |
| `LLM_TEMPERATURE` | `0.7` | Sampling temperature |
| `LLM_TIMEOUT_CHAT`, `LLM_TIMEOUT_STREAMING`, `LLM_TIMEOUT_EMBEDDING`, `LLM_TIMEOUT_HEALTH` | `120`, `60`, `60`, `1` | Seconds |
| `LLM_MAX_CONTEXT_HISTORY` | `3` | Conversation entries kept for context |
| `LLM_STORE_API_CALLS` | off | `1`, `true` or `yes` lets the provider store calls; off sends `store=False` |
| `LLM_REASONING_EFFORT` | — | OpenAI: `low`, `medium`, `high` (`minimal` for GPT-5); Anthropic: `low` to `max` |
| `LISABA_PROMPT_CACHE` | `1` | `0` turns off Anthropic prompt caching of the system prompt |
| `LISABA_LLM_HTTP_POOL_LIMIT`, `LISABA_LLM_HTTP_POOL_LIMIT_PER_HOST` | `100`, `20` | Connection pool of the HTTP client |
| `CF_AI_GATEWAY_URL` | — | Route the hosted providers through a Cloudflare AI Gateway |

## API

| Name | Does |
|---|---|
| `LLMService(config=None, *, api_key_override=None, provider_override=None)` | Detects the hosted provider from the key; local servers wait for the first request |
| `await LLMService.create(...)` | The same, and looks for local servers now |
| `chat_completion(messages, temperature=None, max_tokens=150, model=None, timeout=None, response_format=None)` | The answer, as text |
| `stream_chat_completion(messages, temperature=None, max_tokens=150)` | The answer, in chunks |
| `generate_response(prompt, ...)`, `generate_streaming_response(prompt, ...)` | The same, from one prompt |
| `create_embedding(text)`, `create_embeddings(texts)` | Embedding vectors |
| `await is_ready()` | Whether a provider would answer; sends no completion |
| `is_available()`, `get_provider_status()` | The provider state |
| `await close()` | Closes the HTTP sessions |
| `lisaba_llm.errors` | `FrameworkError`, `LLMProviderError`, `ConfigurationError`, `ServiceError`, `ErrorCategory`, `is_transient_error`, `is_permanent_error`, `is_degradable_error`, `categorize_error`, `get_actionable_error_message` |
| `lisaba_llm.retry` | `RetryConfig`, `get_default_llm_retry_config`, `async_retry_with_backoff`, `async_retry_llm_operation`, `create_retry_decorator` |

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
