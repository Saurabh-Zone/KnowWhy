"""Google Gemini provider adapter built on the current `google-genai` SDK.

Design notes:
- Chat uses the Interactions API (`client.interactions.create`) with `store=False`
  so local RAG document snippets are not retained server-side by default.
- Sampling parameters like `temperature`/`top_p`/`top_k` are intentionally omitted
  because Gemini 3.6+ and Gemini 4 models ignore them.
- Embeddings use `client.models.embed_content` (e.g. `gemini-embedding-2`).
- Speech-to-text uses `gemini-transcribe-1` on `v1beta`.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterator
from typing import Any, Literal

from knowwhy.providers.base import (
    ChatResponse,
    EmbeddingResponse,
    ProviderError,
    TranscriptResponse,
    sanitize_error_message,
)

MAX_INLINE_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MB limit for inline audio requests


def _default_gemini_client(api_key: str, *, api_version: str | None = None) -> Any:
    from google import genai

    if api_version:
        return genai.Client(
            api_key=api_key,
            http_options={"api_version": api_version},
        )
    return genai.Client(api_key=api_key)


class GeminiProvider:
    """Adapter for Gemini chat, embeddings, and audio transcription."""

    provider = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._api_key = api_key
        self._client_factory = client_factory or _default_gemini_client

    def _client(self, *, api_version: str | None = None) -> Any:
        return self._client_factory(self._api_key, api_version=api_version)

    def _build_interaction_kwargs(
        self,
        prompt: str,
        *,
        model: str,
        system_instruction: str | None,
        max_output_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model,
            "input": prompt,
            "store": False,
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if max_output_tokens is not None:
            kwargs["generation_config"] = {"max_output_tokens": max_output_tokens}
        if stream:
            kwargs["stream"] = True
        return kwargs

    def chat(
        self,
        prompt: str,
        *,
        model: str,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> ChatResponse:
        kwargs = self._build_interaction_kwargs(
            prompt,
            model=model,
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
            stream=False,
        )
        try:
            interaction = self._client().interactions.create(**kwargs)
        except Exception as exc:
            raise ProviderError(
                f"Gemini chat failed ({model}): {sanitize_error_message(str(exc), self._api_key)}"
            ) from exc

        usage = getattr(interaction, "usage", None)
        input_tokens = getattr(usage, "total_input_tokens", None) or getattr(
            usage, "input_tokens", None
        )
        output_tokens = getattr(usage, "total_output_tokens", None) or getattr(
            usage, "output_tokens", None
        )
        return ChatResponse(
            text=getattr(interaction, "output_text", None) or "",
            provider=self.provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def stream_chat(
        self,
        prompt: str,
        *,
        model: str,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Iterator[str]:
        kwargs = self._build_interaction_kwargs(
            prompt,
            model=model,
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
            stream=True,
        )
        try:
            events = self._client().interactions.create(**kwargs)
            for event in events:
                if getattr(event, "event_type", None) == "step.delta":
                    delta = getattr(event, "delta", None)
                    if getattr(delta, "type", None) == "text":
                        chunk = getattr(delta, "text", None)
                        if chunk:
                            yield chunk
        except Exception as exc:
            raise ProviderError(
                f"Gemini streaming failed ({model}): {sanitize_error_message(str(exc), self._api_key)}"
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

        from google.genai import types

        config = (
            types.EmbedContentConfig(output_dimensionality=dimensions)
            if dimensions is not None
            else None
        )
        try:
            call_kwargs: dict[str, Any] = {"model": model, "contents": texts}
            if config is not None:
                call_kwargs["config"] = config
            response = self._client().models.embed_content(**call_kwargs)
        except Exception as exc:
            raise ProviderError(
                f"Gemini embedding failed ({model}): {sanitize_error_message(str(exc), self._api_key)}"
            ) from exc

        vectors = [list(item.values) for item in (getattr(response, "embeddings", None) or [])]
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
        if len(audio_bytes) > MAX_INLINE_AUDIO_BYTES:
            raise ProviderError(
                f"Audio payload ({len(audio_bytes)} bytes) exceeds the 20 MB inline limit."
            )

        transcription_config: dict[str, Any] = {"mode": {"type": mode}}
        if language:
            transcription_config["language_codes"] = [language]

        encoded = base64.b64encode(audio_bytes).decode("utf-8")
        try:
            interaction = self._client(api_version="v1beta").interactions.create(
                model=model,
                input=[
                    {
                        "type": "audio",
                        "data": encoded,
                        "mime_type": mime_type,
                    }
                ],
                generation_config={"transcription_config": transcription_config},
                store=False,
            )
        except Exception as exc:
            raise ProviderError(
                f"Gemini transcription failed ({model}): {sanitize_error_message(str(exc), self._api_key)}"
            ) from exc

        return TranscriptResponse(
            text=getattr(interaction, "output_text", None) or "",
            provider=self.provider,
            model=model,
        )
