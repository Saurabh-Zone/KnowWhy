"""Shared types, errors, and provider metadata for KnowWhy's multi-provider router."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal, Protocol

ProviderRole = Literal["chat", "embed", "stt"]

OPENAI_COMPAT_BASE_URLS: dict[str, str | None] = {
    "openai": None,  # Uses OpenAI SDK default https://api.openai.com/v1
    "deepseek": "https://api.deepseek.com",
    "grok": "https://api.x.ai/v1",
    "custom": None,  # Requires AppSettings.custom_base_url
}

DEFAULT_CHAT_MODELS: dict[str, str] = {
    "gemini": "gemini-helium",
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
    "grok": "grok-3-mini",
    "custom": "",
}

DEFAULT_EMBED_MODELS: dict[str, str] = {
    "gemini": "gemini-embedding-2",
    "openai": "text-embedding-3-small",
    "custom": "",
}

DEFAULT_STT_MODELS: dict[str, str] = {
    "gemini": "gemini-transcribe-1",
    "openai": "whisper-1",
    "custom": "",
}


class ProviderError(RuntimeError):
    """Raised when an AI provider call fails or is misconfigured."""


class MissingApiKeyError(ProviderError):
    """Raised when no API key is stored in Windows Credential Manager for a provider."""


def sanitize_error_message(message: str, api_key: str | None) -> str:
    """Redact any accidental echo of the raw API key from error text."""
    if api_key and len(api_key.strip()) >= 4:
        return message.replace(api_key.strip(), "***REDACTED***")
    return message


@dataclass(frozen=True)
class ChatResponse:
    """Normalized chat completion result across providers."""

    text: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class EmbeddingResponse:
    """Normalized batch embedding result across providers."""

    vectors: list[list[float]]
    provider: str
    model: str
    dimensions: int


@dataclass(frozen=True)
class TranscriptResponse:
    """Normalized speech-to-text result across providers."""

    text: str
    provider: str
    model: str


@dataclass(frozen=True)
class ConnectionCheckResult:
    """Safe, secret-free diagnostic result for testing a provider role."""

    ok: bool
    provider: str
    role: ProviderRole
    model: str
    latency_ms: int
    detail: str = ""
    extra: dict[str, str | int] = field(default_factory=dict)


class ProviderAdapter(Protocol):
    """Minimal contract implemented by every provider backend."""

    provider: str

    def chat(
        self,
        prompt: str,
        *,
        model: str,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> ChatResponse: ...

    def stream_chat(
        self,
        prompt: str,
        *,
        model: str,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Iterator[str]: ...

    def embed(
        self,
        texts: list[str],
        *,
        model: str,
        dimensions: int | None = None,
    ) -> EmbeddingResponse: ...

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        model: str,
        mime_type: str = "audio/wav",
        filename: str = "audio.wav",
        mode: Literal["smart", "verbatim"] = "smart",
        language: str | None = None,
    ) -> TranscriptResponse: ...
