# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-25

The first public release.

### Added

- `LLMService`: chat, streaming and embeddings over twelve hosted providers (OpenAI-compatible HTTP, Anthropic through its SDK) and local llama-server or Ollama, with fallback, retry and per-instance keys.
- `lisaba_llm.errors`: error classes and their classification (transient, permanent, degradable).
- `lisaba_llm.retry`: `RetryConfig` and the retry helpers.

[Unreleased]: https://github.com/kionowo/lisaba-llm/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kionowo/lisaba-llm/releases/tag/v0.1.0
