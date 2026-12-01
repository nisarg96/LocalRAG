# Changelog

All notable changes to this project are documented here. The format follows Keep a Changelog, and the project uses semantic versioning.

## [Unreleased]

### Removed
- The in-app coding agent: the agent tab, the /api/agent/* endpoints, the `agent:` config section and the agent docs. A migration (007) drops its database tables. The feature will be redesigned.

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
