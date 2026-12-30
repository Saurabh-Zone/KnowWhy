"""Multi-provider API adapters and role-based router for KnowWhy."""

from knowwhy.providers.base import (
    DEFAULT_CHAT_MODELS,
    DEFAULT_EMBED_MODELS,
    DEFAULT_STT_MODELS,
    OPENAI_COMPAT_BASE_URLS,
    ChatResponse,
    ConnectionCheckResult,
    EmbeddingResponse,
    MissingApiKeyError,
    ProviderError,
    ProviderRole,
    TranscriptResponse,
)
from knowwhy.providers.gemini_provider import GeminiProvider
from knowwhy.providers.openai_compat_provider import OpenAICompatProvider
from knowwhy.providers.router import ProviderRouter

__all__ = [
    "ChatResponse",
    "ConnectionCheckResult",
    "DEFAULT_CHAT_MODELS",
    "DEFAULT_EMBED_MODELS",
    "DEFAULT_STT_MODELS",
    "EmbeddingResponse",
    "GeminiProvider",
    "MissingApiKeyError",
    "OPENAI_COMPAT_BASE_URLS",
    "OpenAICompatProvider",
    "ProviderError",
    "ProviderRole",
    "ProviderRouter",
    "TranscriptResponse",
]
