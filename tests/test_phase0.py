"""Phase 0 checkpoint tests: AppData paths, atomic settings, and Windows Credential Manager."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from knowwhy.core.config import AppPaths, AppSettings, load_settings, save_settings
from knowwhy.core.secrets import (
    delete_api_key,
    get_api_key,
    has_api_key,
    list_configured_providers,
    mask_api_key,
    save_api_key,
)

TEST_SERVICE = "KnowWhy-Phase0-Test"


def test_app_paths_resolve_and_create_dirs(tmp_path: Path) -> None:
    paths = AppPaths.resolve(root_override=tmp_path / "KnowWhy")
    paths.ensure_dirs()

    assert paths.chroma_dir.is_dir()
    assert paths.uploads_dir.is_dir()
    assert paths.logs_dir.is_dir()
    assert paths.temp_audio_dir.is_dir()
    assert paths.settings_file.name == "settings.json"
    assert paths.registry_db.name == "registry.sqlite3"


def test_default_windows_path_is_outside_repo() -> None:
    paths = AppPaths.resolve()
    repo_root = Path(__file__).resolve().parents[1]

    assert "KnowWhy" in str(paths.root)
    assert repo_root not in paths.root.parents


def test_settings_round_trip_and_no_api_key_fields(tmp_path: Path) -> None:
    paths = AppPaths.resolve(root_override=tmp_path / "KnowWhy")
    defaults = load_settings(paths)
    assert defaults.chat_provider == "gemini"
    assert defaults.embed_provider == "gemini"
    assert defaults.stt_provider == "gemini"

    updated = AppSettings(
        chat_provider="deepseek",
        chat_model="deepseek-chat",
        chunk_size=650,
        chunk_overlap=100,
    )
    saved_path = save_settings(updated, paths)
    reloaded = load_settings(paths)

    assert reloaded.chat_provider == "deepseek"
    assert reloaded.chunk_size == 650
    assert reloaded.embedding_signature == "gemini__gemini-embedding-2__1536"

    raw = json.loads(saved_path.read_text(encoding="utf-8"))
    for key in raw:
        assert "api_key" not in key.lower()
        assert "secret" not in key.lower()


def test_mask_api_key() -> None:
    assert mask_api_key(None) == ""
    assert mask_api_key("short") == "*****"
    assert mask_api_key("AIzaSyDUMMYTESTKEY1234") == "AIza...1234"


def test_keyring_persists_across_processes_and_cleans_up() -> None:
    dummy = "AIzaSyPHASE0DUMMYKEY9876"
    try:
        save_api_key("gemini", dummy, service_name=TEST_SERVICE)
        assert has_api_key("gemini", service_name=TEST_SERVICE) is True

        # Verify retrieval in a brand-new Python process (proves OS persistence!)
        check = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from knowwhy.core.secrets import get_api_key; "
                    f"print(get_api_key('gemini', service_name={TEST_SERVICE!r}))"
                ),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert check.stdout.strip() == dummy

        status = list_configured_providers(service_name=TEST_SERVICE)
        assert status["gemini"] is True
        assert status["openai"] is False
    finally:
        deleted = delete_api_key("gemini", service_name=TEST_SERVICE)
        assert deleted is True
        assert get_api_key("gemini", service_name=TEST_SERVICE) is None
        assert delete_api_key("gemini", service_name=TEST_SERVICE) is False


def test_rejects_unknown_provider_and_empty_key() -> None:
    with pytest.raises(ValueError, match="Unsupported provider"):
        save_api_key("unknown_llm", "abc123", service_name=TEST_SERVICE)
    with pytest.raises(ValueError, match="cannot be empty"):
        save_api_key("gemini", "   ", service_name=TEST_SERVICE)
