# Changelog

All notable changes to this project are documented here. The format follows Keep a Changelog, and the project uses semantic versioning.

## [Unreleased]

## [0.2.0] - 2026-12-22

### Removed
- The in-app coding agent: the agent tab, the /api/agent/* endpoints, the `agent:` config section and the agent docs. A migration (007) drops its database tables. The feature will be redesigned.
- The empty, unused `localrag.store` package.

### Added
- Training honours `model.unload_during_training` by releasing the chat model while it trains.

### Fixed
- Security: a Content-Security-Policy stops rendered answers from loading remote resources; the API token is compared as bytes, so non-ASCII headers get 403 instead of 500; source paths are compared case-insensitively on macOS; indexing never walks into credential folders under a parent source.
- Ingest: knowledge corrections are re-embedded when the embedding model changes; nested archive members are kept on an unchanged reindex; chunk overlap is capped at half the window.
- Models and training: a failed load reports an error instead of staying in loading; a model switch or retry is refused while a model is loading; adapter activation is refused while a download, load or other heavy job runs; the length-filter tokenizer reloads after a model switch.
- Chat: overlapping turns no longer collide on the message sequence number.
- Sources: an empty `source_ids` list indexes nothing.
- Web page: a message typed while a reply streams is kept; index jobs are polled one request at a time and keep being tracked after a failed refresh; Activate is offered only for adapters that can be activated, and the training poll survives an error.
- Config defaults in code match config.yaml; the usage summary window boundary day is exact; a non-object offline marker file counts as no marker; `run.py` shows the manual uv install hint when pip install fails.

## [0.1.0] - 2026-12-01

### Added
- Homebrew install from the nisarg96/localrag tap and a `localrag` command (`localrag start`, `localrag start --no-browser`, `localrag --version`).
- Model download progress in the web page: per-file progress, overall percent, status text, and Retry on error (`GET /api/models/progress`).
- Documentation split into docs/, with docs/llms.txt for AI agents.
- MIT license.
- In-app coding agent: plan, manual (default) and auto modes, exact-match edits with per-hunk approval, sandboxed allowlisted commands, checkpoints with undo, skills, read-only explorer helpers, and a resumable run history (/api/agent/*).

### Changed
- README reduced to what it is, install, start and links. Moved sections are in docs/ unchanged.
- App data under Homebrew lives in ~/Library/Application Support/LocalRAG (override with LOCALRAG_DATA_DIR).

### Removed
- The phase-1 agent loop (localrag/agent/loop.py). POST /api/agent/run is kept for compatibility.
