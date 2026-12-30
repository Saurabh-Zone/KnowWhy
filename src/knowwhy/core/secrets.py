"""Secure API key storage using the OS keyring (Windows Credential Manager).

Why NOT store API keys in a .env or settings.json file?
- Anyone downloading KnowWhy from GitHub could accidentally commit or share a plaintext file.
- Windows Credential Manager encrypts credentials tied to the logged-in Windows user account.
- Logs and UI responses only ever see `mask_api_key(...)`, never the raw secret.
"""

from __future__ import annotations

import keyring
from keyring.errors import PasswordDeleteError

from knowwhy import APP_NAME

SUPPORTED_PROVIDERS: tuple[str, ...] = (
    "gemini",
    "openai",
    "deepseek",
    "grok",
    "custom",
)


def _validate_provider(provider: str) -> str:
    normalized = provider.strip().lower()
    if normalized not in SUPPORTED_PROVIDERS:
        allowed = ", ".join(SUPPORTED_PROVIDERS)
        raise ValueError(f"Unsupported provider '{provider}'. Allowed: {allowed}")
    return normalized


def _account_name(provider: str) -> str:
    return f"api_key:{_validate_provider(provider)}"


def save_api_key(provider: str, api_key: str, *, service_name: str = APP_NAME) -> None:
    """Save or overwrite a provider API key in Windows Credential Manager."""
    cleaned = api_key.strip()
    if not cleaned:
        raise ValueError("API key cannot be empty.")
    keyring.set_password(service_name, _account_name(provider), cleaned)


def get_api_key(provider: str, *, service_name: str = APP_NAME) -> str | None:
    """Return the stored API key for a provider, or None if not configured."""
    value = keyring.get_password(service_name, _account_name(provider))
    return value.strip() if value else None


def delete_api_key(provider: str, *, service_name: str = APP_NAME) -> bool:
    """Remove a provider API key. Returns True if a key existed and was deleted."""
    try:
        keyring.delete_password(service_name, _account_name(provider))
        return True
    except PasswordDeleteError:
        return False


def has_api_key(provider: str, *, service_name: str = APP_NAME) -> bool:
    """Check whether an API key is stored without returning its value."""
    return bool(get_api_key(provider, service_name=service_name))


def list_configured_providers(*, service_name: str = APP_NAME) -> dict[str, bool]:
    """Return a map of supported providers -> whether a key is saved."""
    return {
        provider: has_api_key(provider, service_name=service_name)
        for provider in SUPPORTED_PROVIDERS
    }


def mask_api_key(api_key: str | None) -> str:
    """Format an API key safely for UI display or logs (never reveal the full key)."""
    if not api_key:
        return ""
    stripped = api_key.strip()
    if len(stripped) <= 8:
        return "*" * len(stripped)
    return f"{stripped[:4]}...{stripped[-4:]}"
