"""Application paths and non-secret settings management for KnowWhy.

Why separate this from secrets.py?
- On Windows, installed apps live under `Program Files` which is read-only for normal users.
- Mutable user data (ChromaDB vectors, SQLite registry, uploaded file copies, logs, settings.json)
  belongs in `%APPDATA%\\KnowWhy`.
- API keys NEVER belong in `settings.json`; they go in Windows Credential Manager via `secrets.py`.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from platformdirs import user_data_dir

from knowwhy import APP_NAME


@dataclass(frozen=True)
class AppPaths:
    """Resolved Windows/OS user-data directories for KnowWhy."""

    root: Path
    settings_file: Path
    chroma_dir: Path
    uploads_dir: Path
    logs_dir: Path
    temp_audio_dir: Path
    registry_db: Path

    @classmethod
    def resolve(cls, root_override: Path | None = None) -> AppPaths:
        """Resolve paths under `%APPDATA%\\KnowWhy` (or an explicit test override)."""
        root = (
            Path(root_override)
            if root_override is not None
            else Path(user_data_dir(APP_NAME, appauthor=False, roaming=True))
        )
        return cls(
            root=root,
            settings_file=root / "settings.json",
            chroma_dir=root / "chroma_db",
            uploads_dir=root / "uploads",
            logs_dir=root / "logs",
            temp_audio_dir=root / "temp_audio",
            registry_db=root / "registry.sqlite3",
        )

    def ensure_dirs(self) -> None:
        """Create all required application directories if they do not exist."""
        for folder in (
            self.root,
            self.chroma_dir,
            self.uploads_dir,
            self.logs_dir,
            self.temp_audio_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)


@dataclass
class AppSettings:
    """Non-secret user preferences.

    Notice the 3 independent model roles:
    - Chat/Reasoning LLM (e.g., Gemini, OpenAI, DeepSeek, Grok)
    - Embedding Model (e.g., gemini-embedding-2, text-embedding-3-small)
    - Speech-to-Text Model (e.g., gemini-3.5-transcribe, whisper-1)

    Separating these lets a user pair, say, DeepSeek for chat with Gemini for embeddings and voice.
    """

    # Role 1: Chat / Answer Generation
    chat_provider: str = "gemini"
    chat_model: str = "gemini-helium"

    # Role 2: Embeddings (locked per ChromaDB collection!)
    embed_provider: str = "gemini"
    embed_model: str = "gemini-embedding-2"
    embed_dimensions: int = 1536

    # Role 3: Speech-to-Text (Voice questions)
    stt_provider: str = "gemini"
    stt_model: str = "gemini-transcribe-1"

    # Optional OpenAI-compatible base URL (for custom/self-hosted endpoints)
    custom_base_url: str = ""

    # RAG tuning defaults (we will measure & tune these in Phase 2, 3, and 6)
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    hybrid_search: bool = True
    hybrid_alpha: float = 0.7  # 1.0 = pure vector similarity, 0.0 = pure BM25 keyword

    # UX preferences
    auto_send_voice: bool = False
    schema_version: int = field(default=1)

    @property
    def embedding_signature(self) -> str:
        """Unique key identifying the vector space used in ChromaDB."""
        return f"{self.embed_provider}__{self.embed_model}__{self.embed_dimensions}"


def load_settings(paths: AppPaths | None = None) -> AppSettings:
    """Load non-secret settings from disk, falling back to defaults on first run."""
    target = paths or AppPaths.resolve()
    if not target.settings_file.exists():
        return AppSettings()

    raw = json.loads(target.settings_file.read_text(encoding="utf-8"))
    valid_fields = AppSettings.__dataclass_fields__.keys()
    filtered = {k: v for k, v in raw.items() if k in valid_fields}
    return AppSettings(**filtered)


def save_settings(settings: AppSettings, paths: AppPaths | None = None) -> Path:
    """Write settings.json atomically so a crash mid-write never corrupts config."""
    target = paths or AppPaths.resolve()
    target.ensure_dirs()

    payload = json.dumps(asdict(settings), indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.root, prefix="settings_", suffix=".tmp", text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(payload)
        os.replace(tmp_name, target.settings_file)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return target.settings_file
