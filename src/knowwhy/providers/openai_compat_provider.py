"""OpenAI-compatible provider adapter covering OpenAI, DeepSeek, Grok, and custom endpoints."""

from __future__ import annotations

import io
from collections.abc import Callable, Iterator
from typing import Any, Literal

from knowwhy.providers.base import (
    OPENAI_COMPAT_BASE_URLS,
    ChatResponse,
    EmbeddingResponse,
    ProviderError,
    TranscriptResponse,
    sanitize_error_message,
)


def _default_openai_client(api_key: str, *, base_url: str | None = None) -> Any:
    from openai import OpenAI

    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


class OpenAICompatProvider:
    """Adapter for OpenAI and any OpenAI-compatible API (DeepSeek, Grok, custom)."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        *,
        base_url: str | None = None,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        normalized = provider.strip().lower()
        if normalized not in OPENAI_COMPAT_BASE_URLS:
            raise ValueError(f"Unsupported OpenAI-compatible provider '{provider}'.")

        resolved_url = (base_url or "").strip() or OPENAI_COMPAT_BASE_URLS[normalized]
        if normalized == "custom" and not resolved_url:
            raise ProviderError(
                "Custom provider requires `custom_base_url` to be configured in settings."
            )

        self.provider = normalized
        self._api_key = api_key
        self._base_url = resolved_url
        self._client_factory = client_factory or _default_openai_client

    def _client(self) -> Any:
        return self._client_factory(self._api_key, base_url=self._base_url)

    def _build_messages(
        self, prompt: str, system_instruction: str | None
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        return messages

    def chat(
        self,
        prompt: str,
        *,
        model: str,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> ChatResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": self._build_messages(prompt, system_instruction),
        }
        if max_output_tokens is not None:
            kwargs["max_tokens"] = max_output_tokens
        try:
            response = self._client().chat.completions.create(**kwargs)
        except Exception as exc:
            raise ProviderError(
                f"{self.provider} chat failed ({model}): {sanitize_error_message(str(exc), self._api_key)}"
            ) from exc

        choices = getattr(response, "choices", None) or []
        text = ""
        if choices and getattr(choices[0], "message", None) is not None:
            text = choices[0].message.content or ""

        usage = getattr(response, "usage", None)
        return ChatResponse(
            text=text,
            provider=self.provider,
            model=model,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
        )

    def stream_chat(
        self,
        prompt: str,
        *,
        model: str,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Iterator[str]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": self._build_messages(prompt, system_instruction),
            "stream": True,
        }
        if max_output_tokens is not None:
            kwargs["max_tokens"] = max_output_tokens
        try:
            stream = self._client().chat.completions.create(**kwargs)
            for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    text = getattr(delta, "content", None)
                    if text:
                        yield text
        except Exception as exc:
            raise ProviderError(
                f"{self.provider} streaming failed ({model}): {sanitize_error_message(str(exc), self._api_key)}"
            ) from exc

    def embed(
        self,
        texts: list[str],
        *,
        model: str,
        dimensions: int | None = None,
    ) -> EmbeddingResponse:
        if not texts:
            return EmbeddingResponse(
                vectors=[],
                provider=self.provider,
                model=model,
                dimensions=dimensions or 0,
            )

        kwargs: dict[str, Any] = {"model": model, "input": texts}
        if dimensions is not None and dimensions > 0:
            kwargs["dimensions"] = dimensions
        try:
            response = self._client().embeddings.create(**kwargs)
        except Exception as exc:
            raise ProviderError(
                f"{self.provider} embedding failed ({model}): {sanitize_error_message(str(exc), self._api_key)}"
            ) from exc

        vectors = [list(item.embedding) for item in (getattr(response, "data", None) or [])]
        actual_dim = len(vectors[0]) if vectors else (dimensions or 0)
        return EmbeddingResponse(
            vectors=vectors,
            provider=self.provider,
            model=model,
            dimensions=actual_dim,
        )

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        model: str,
        mime_type: str = "audio/wav",
        filename: str = "audio.wav",
        mode: Literal["smart", "verbatim"] = "smart",
        language: str | None = None,
    ) -> TranscriptResponse:
        if not audio_bytes:
            raise ValueError("Audio payload cannot be empty.")

        buf = io.BytesIO(audio_bytes)
        buf.name = filename
        kwargs: dict[str, Any] = {"model": model, "file": buf}
        if language:
            kwargs["language"] = language
        try:
            response = self._client().audio.transcriptions.create(**kwargs)
        except Exception as exc:
            raise ProviderError(
                f"{self.provider} transcription failed ({model}): {sanitize_error_message(str(exc), self._api_key)}"
            ) from exc

        text = response if isinstance(response, str) else (getattr(response, "text", None) or "")
        return TranscriptResponse(
            text=text,
            provider=self.provider,
            model=model,
        )
