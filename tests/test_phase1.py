"""Phase 1 checkpoint tests: multi-provider adapters, router, and error redaction."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any

import pytest

from knowwhy.core.config import AppSettings
from knowwhy.providers import (
    GeminiProvider,
    MissingApiKeyError,
    OpenAICompatProvider,
    ProviderError,
    ProviderRouter,
)


class _FakeGeminiClient:
    def __init__(self, *, api_key: str, api_version: str | None = None) -> None:
        self.api_key = api_key
        self.api_version = api_version
        self.calls: list[dict[str, Any]] = []
        self.interactions = SimpleNamespace(create=self._create_interaction)
        self.models = SimpleNamespace(embed_content=self._embed_content)

    def _create_interaction(self, **kwargs: Any) -> Any:
        self.calls.append({"op": "interactions.create", "api_version": self.api_version, **kwargs})
        if kwargs.get("stream"):
            return iter(
                [
                    SimpleNamespace(event_type="interaction.created"),
                    SimpleNamespace(
                        event_type="step.delta",
                        delta=SimpleNamespace(type="thought_summary", text="thinking..."),
                    ),
                    SimpleNamespace(
                        event_type="step.delta",
                        delta=SimpleNamespace(type="text", text="Hello "),
                    ),
                    SimpleNamespace(
                        event_type="step.delta",
                        delta=SimpleNamespace(type="text", text="world!"),
                    ),
                    SimpleNamespace(event_type="interaction.completed"),
                ]
            )
        input_val = kwargs.get("input")
        if isinstance(input_val, list) and input_val and input_val[0].get("type") == "audio":
            return SimpleNamespace(output_text="Transcribed speech")
        return SimpleNamespace(
            output_text="OK from Gemini",
            usage=SimpleNamespace(total_input_tokens=10, total_output_tokens=4),
        )

    def _embed_content(self, **kwargs: Any) -> Any:
        self.calls.append({"op": "models.embed_content", **kwargs})
        texts = kwargs["contents"]
        cfg = kwargs.get("config")
        dim = getattr(cfg, "output_dimensionality", None) or 4
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1] * dim) for _ in texts]
        )


class _FakeOpenAIClient:
    def __init__(self, *, api_key: str, base_url: str | None = None) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create_chat)
        )
        self.embeddings = SimpleNamespace(create=self._create_embedding)
        self.audio = SimpleNamespace(
            transcriptions=SimpleNamespace(create=self._create_transcription)
        )

    def _create_chat(self, **kwargs: Any) -> Any:
        self.calls.append({"op": "chat.completions.create", "base_url": self.base_url, **kwargs})
        if kwargs.get("stream"):
            return iter(
                [
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Deep"))]
                    ),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Seek"))]
                    ),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]
                    ),
                ]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="OK from compat"))],
            usage=SimpleNamespace(prompt_tokens=8, completion_tokens=3),
        )

    def _create_embedding(self, **kwargs: Any) -> Any:
        self.calls.append({"op": "embeddings.create", "base_url": self.base_url, **kwargs})
        dim = kwargs.get("dimensions") or 3
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.2] * dim) for _ in kwargs["input"]]
        )

    def _create_transcription(self, **kwargs: Any) -> Any:
        self.calls.append({"op": "audio.transcriptions.create", "base_url": self.base_url, **kwargs})
        return SimpleNamespace(text="Whisper transcript")


def test_gemini_chat_stream_embed_and_transcribe() -> None:
    created: list[_FakeGeminiClient] = []

    def factory(api_key: str, *, api_version: str | None = None) -> _FakeGeminiClient:
        client = _FakeGeminiClient(api_key=api_key, api_version=api_version)
        created.append(client)
        return client

    provider = GeminiProvider("GEM-SECRET-1234", client_factory=factory)

    # Chat
    chat = provider.chat(
        "Say hi",
        model="gemini-helium",
        system_instruction="Be brief.",
        max_output_tokens=64,
    )
    assert chat.text == "OK from Gemini"
    assert chat.input_tokens == 10
    assert chat.output_tokens == 4
    call = created[-1].calls[0]
    assert call["store"] is False
    assert call["system_instruction"] == "Be brief."
    assert call["generation_config"] == {"max_output_tokens": 64}
    assert "temperature" not in call

    # Stream
    chunks = list(provider.stream_chat("Hi", model="gemini-helium"))
    assert chunks == ["Hello ", "world!"]

    # Embeddings
    emb = provider.embed(["a", "b"], model="gemini-embedding-2", dimensions=1536)
    assert emb.dimensions == 1536
    assert len(emb.vectors) == 2
    assert len(emb.vectors[0]) == 1536

    # Transcribe (must use v1beta + inline base64 + transcription_config.mode)
    raw_audio = b"RIFFfakewavbytes"
    tr = provider.transcribe(
        raw_audio,
        model="gemini-transcribe-1",
        mime_type="audio/wav",
        mode="smart",
        language="en-US",
    )
    assert tr.text == "Transcribed speech"
    tr_client = created[-1]
    assert tr_client.api_version == "v1beta"
    tr_call = tr_client.calls[0]
    assert tr_call["store"] is False
    assert tr_call["input"][0]["data"] == base64.b64encode(raw_audio).decode("utf-8")
    assert tr_call["generation_config"]["transcription_config"] == {
        "mode": {"type": "smart"},
        "language_codes": ["en-US"],
    }


def test_gemini_error_redacts_api_key() -> None:
    secret = "AIzaSyVERYSECRETKEY9999"

    def broken_factory(api_key: str, *, api_version: str | None = None) -> Any:
        def boom(**kwargs: Any) -> Any:
            raise RuntimeError(f"Auth failed for key={secret}")

        return SimpleNamespace(interactions=SimpleNamespace(create=boom))

    provider = GeminiProvider(secret, client_factory=broken_factory)
    with pytest.raises(ProviderError) as exc_info:
        provider.chat("hi", model="gemini-helium")

    assert secret not in str(exc_info.value)
    assert "***REDACTED***" in str(exc_info.value)


def test_openai_compat_base_urls_and_custom_validation() -> None:
    seen: list[_FakeOpenAIClient] = []

    def factory(api_key: str, *, base_url: str | None = None) -> _FakeOpenAIClient:
        client = _FakeOpenAIClient(api_key=api_key, base_url=base_url)
        seen.append(client)
        return client

    deepseek = OpenAICompatProvider("deepseek", "ds-key", client_factory=factory)
    assert deepseek.chat("ping", model="deepseek-chat").text == "OK from compat"
    assert seen[-1].base_url == "https://api.deepseek.com"
    assert list(deepseek.stream_chat("ping", model="deepseek-chat")) == ["Deep", "Seek"]

    grok = OpenAICompatProvider("grok", "gk-key", client_factory=factory)
    grok.chat("ping", model="grok-3-mini")
    assert seen[-1].base_url == "https://api.x.ai/v1"

    openai = OpenAICompatProvider("openai", "oa-key", client_factory=factory)
    assert openai.embed(["hello"], model="text-embedding-3-small", dimensions=8).dimensions == 8
    assert seen[-1].base_url is None
    assert openai.transcribe(b"wavbytes", model="whisper-1").text == "Whisper transcript"

    with pytest.raises(ProviderError, match="custom_base_url"):
        OpenAICompatProvider("custom", "c-key", client_factory=factory)

    custom = OpenAICompatProvider(
        "custom",
        "c-key",
        base_url="http://localhost:11434/v1",
        client_factory=factory,
    )
    custom.chat("ping", model="llama3.2")
    assert seen[-1].base_url == "http://localhost:11434/v1"


def test_router_mixes_roles_independently_and_checks_keys() -> None:
    settings = AppSettings(
        chat_provider="deepseek",
        chat_model="deepseek-chat",
        embed_provider="gemini",
        embed_model="gemini-embedding-2",
        embed_dimensions=768,
        stt_provider="gemini",
        stt_model="gemini-transcribe-1",
    )
    keys = {"deepseek": "ds-secret", "gemini": "gem-secret"}

    router = ProviderRouter(
        settings,
        key_lookup=lambda p: keys.get(p),
        gemini_client_factory=lambda k, api_version=None: _FakeGeminiClient(
            api_key=k, api_version=api_version
        ),
        openai_client_factory=lambda k, base_url=None: _FakeOpenAIClient(
            api_key=k, base_url=base_url
        ),
    )

    chat_res = router.chat("Explain RAG")
    assert chat_res.provider == "deepseek"
    assert chat_res.model == "deepseek-chat"

    emb_res = router.embed(["chunk 1"])
    assert emb_res.provider == "gemini"
    assert emb_res.dimensions == 768

    stt_res = router.transcribe(b"audio")
    assert stt_res.provider == "gemini"
    assert stt_res.text == "Transcribed speech"

    # Connectivity checks
    assert router.test_connection("chat").ok is True
    embed_check = router.test_connection("embed")
    assert embed_check.ok is True
    assert embed_check.extra["dimensions"] == 768
    assert router.test_connection("stt").ok is True

    # Missing key returns ok=False in test_connection and raises MissingApiKeyError directly
    with pytest.raises(MissingApiKeyError):
        router.chat("hi", provider_override="openai", model_override="gpt-4o-mini")

    missing_check = router.test_connection(
        "chat", provider_override="openai", model_override="gpt-4o-mini"
    )
    assert missing_check.ok is False
    assert "No API key configured" in missing_check.detail


def test_default_settings_use_current_gemini_models() -> None:
    defaults = AppSettings()
    assert defaults.chat_model == "gemini-helium"
    assert defaults.embed_model == "gemini-embedding-2"
    assert defaults.stt_model == "gemini-transcribe-1"
