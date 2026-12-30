# KnowWhy

A **Bring-Your-Own-Key (BYOK)** multi-provider RAG Windows desktop application.  
Upload documents of any format, ask questions by **text or voice**, and get grounded, cited answers backed by local **ChromaDB** storage.

## Phase Tracker

| Phase | Milestone | Status |
| :--- | :--- | :--- |
| **Phase 0** | Environment, `%APPDATA%` paths, atomic config, Windows Credential Manager | Done |
| **Phase 1** | Multi-provider API router (Gemini first, then OpenAI / DeepSeek / Grok) | Done |
| **Phase 2** | Multi-format document parsers + core chunking & text-splitting lab | Pending |
| **Phase 3** | ChromaDB store, embedding-space lock, hybrid BM25 + vector RAG | Pending |
| **Phase 4** | Voice capture & speech-to-text pipeline | Pending |
| **Phase 5** | FastAPI + `pywebview` React/Tailwind desktop UI & onboarding wizard | Pending |
| **Phase 6** | Golden-dataset RAG evaluation & Windows edge-case hardening | Pending |
| **Phase 7** | PyInstaller + Inno Setup installer & automated GitHub Releases | Pending |

## Phase 0 Setup (Local Dev)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
```

> API keys are **never** saved in `.env` or `settings.json`. KnowWhy stores them locally inside **Windows Credential Manager** via `keyring`.
