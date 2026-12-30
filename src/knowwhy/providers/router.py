"""Multi-provider router binding AppSettings roles to Windows Credential Manager keys."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any, Literal

from knowwhy import APP_NAME
from knowwhy.core.config import AppSettings
from knowwhy.core.secrets import SUPPORTED_PROVIDERS, get_api_key
from knowwhy.providers.base import (
    ChatResponse,
    ConnectionCheckResult,
    EmbeddingResponse,
    MissingApiKeyError,
    ProviderAdapter,
    ProviderError,
    ProviderRole,
    TranscriptResponse,
)
from knowwhy.providers.gemini_provider import GeminiProvider
from knowwhy.providers.openai_compat_provider import OpenAICompatProvider


def _validate_provider_name(provider: str) -> str:
    normalized = provider.strip().lower()
    if normalized not in SUPPORTED_PROVIDERS:
        allowed = ", ".join(SUPPORTED_PROVIDERS)
        raise ProviderError(f"Unsupported provider '{provider}'. Allowed: {allowed}")
    return normalized


class ProviderRouter:
    """Routes chat, embedding, and STT calls independently based on `AppSettings`."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        service_name: str = APP_NAME,
        key_lookup: Callable[[str], str | None] | None = None,
        gemini_client_factory: Callable[..., Any] | None = None,
        openai_client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.settings = settings
        self._service_name = service_name
        self._key_lookup = key_lookup or (
            lambda provider: get_api_key(provider, service_name=self._service_name)
        )
        self._gemini_client_factory = gemini_client_factory
        self._openai_client_factory = openai_client_factory

    def _resolve_adapter(self, provider: str) -> ProviderAdapter:
        name = _validate_provider_name(provider)
        api_key = self._key_lookup(name)
        if not api_key:
            raise MissingApiKeyError(
                f"No API key configured for '{name}'. Save one in Windows Credential Manager first."
            )

        if name == "gemini":
            return GeminiProvider(
                api_key,
                client_factory=self._gemini_client_factory,
            )
        return OpenAICompatProvider(
            name,
            api_key,
            base_url=self.settings.custom_base_url if name == "custom" else None,
            client_factory=self._openai_client_factory,
        )

    def chat(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> ChatResponse:
        provider = provider_override or self.settings.chat_provider
        model = model_override or self.settings.chat_model
        adapter = self._resolve_adapter(provider)
        return adapter.chat(
            prompt,
            model=model,
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
        )

    def stream_chat(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> Iterator[str]:
        provider = provider_override or self.settings.chat_provider
        model = model_override or self.settings.chat_model
        adapter = self._resolve_adapter(provider)
        yield from adapter.stream_chat(
            prompt,
            model=model,
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
        )

    def embed(
        self,
        texts: list[str],
        *,
        provider_override: str | None = None,
        model_override: str | None = None,
        dimensions_override: int | None = None,
    ) -> EmbeddingResponse:
        provider = provider_override or self.settings.embed_provider
        model = model_override or self.settings.embed_model
        dimensions = (
            dimensions_override
            if dimensions_override is not None
            else self.settings.embed_dimensions
        )
        adapter = self._resolve_adapter(provider)
        return adapter.embed(texts, model=model, dimensions=dimensions)

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        filename: str = "audio.wav",
        mode: Literal["smart", "verbatim"] = "smart",
        language: str | None = None,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> TranscriptResponse:
        provider = provider_override or self.settings.stt_provider
        model = model_override or self.settings.stt_model
        adapter = self._resolve_adapter(provider)
        return adapter.transcribe(
            audio_bytes,
            model=model,
            mime_type=mime_type,
            filename=filename,
            mode=mode,
            language=language,
        )

    def test_connection(
        self,
        role: ProviderRole,
        *,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> ConnectionCheckResult:
        """Run a lightweight non-destructive check for a configured role."""
        if role == "chat":
            provider = provider_override or self.settings.chat_provider
            model = model_override or self.settings.chat_model
        elif role == "embed":
            provider = provider_override or self.settings.embed_provider
            model = model_override or self.settings.embed_model
        elif role == "stt":
            provider = provider_override or self.settings.stt_provider
            model = model_override or self.settings.stt_model
        else:
            raise ValueError(f"Unsupported role '{role}'. Expected chat, embed, or stt.")

        started = time.perf_counter()
        try:
            if role == "chat":
                resp = self.chat(
                    "Reply with exactly: OK",
                    max_output_tokens=16,
                    provider_override=provider,
                    model_override=model,
                )
                detail = resp.text.strip() or "Connected"
                extra: dict[str, str | int] = {}
            elif role == "embed":
                emb = self.embed(
                    ["KnowWhy connectivity check"],
                    provider_override=provider,
                    model_override=model,
                )
                detail = f"Embedded dimension={emb.dimensions}"
                extra = {"dimensions": emb.dimensions}
            else:
                # Validate key & adapter configuration without sending fake audio billed to user
                self._resolve_adapter(provider)
                detail = "API key and provider configuration present"
                extra = {}

            latency_ms = int((time.perf_counter() - started) * 1000)
            return ConnectionCheckResult(
                ok=True,
                provider=provider,
                role=role,
                model=model,
                latency_ms=latency_ms,
                detail=detail,
                extra=extra,
            )
        except Exception as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            return ConnectionCheckResult(
                ok=False,
                provider=provider,
                role=role,
                model=model,
                latency_ms=latency_ms,
                detail=str(exc),
            )
