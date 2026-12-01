# For AI agents

This page is for AI coding agents working on this repo.

## Setup, test and run

```bash
uv sync --frozen --extra dev
```

```bash
uv run --no-sync pytest
```

```bash
./run.py --no-browser
```

Layout: see [architecture.md](architecture.md).

## Invariants

- The server binds to loopback only.
- Every `/api/*` request carries the `X-LocalRAG-Token` header.
- Errors use the error envelope: `{"error": {"code", "message", "details"}}`.
- `localrag/offline.py` must not import huggingface_hub.
- The static UI has no build step.
- Do not use innerHTML with strings from the server.

## API endpoints

- Web: `GET /api/web/settings`, `PUT /api/web/settings`, `DELETE /api/web/permission`, `GET /api/web/log` (see [web-lookup.md](web-lookup.md)).
- Usage: `GET /api/usage?days=N` (see [usage.md](usage.md)).
- Models: `GET /api/models/progress` and `POST /api/models/progress/retry`.
