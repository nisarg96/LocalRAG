# For AI agents

This page is for AI coding agents working on this repo. The in-app coding agent, which runs inside LocalRAG, is described in [In-app agent](#in-app-agent) below.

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

## In-app agent

LocalRAG has a coding agent in the browser, on the agent tab. It works in a project folder you set.

**Modes.** `plan`, `manual` (the default, set with `agent.default_mode`), and `auto`.

**Approvals.** Edits are approved per hunk, with approve or reject decisions. A decision carries only ids: the browser never sends patch text, argv or paths, and the server uses the stored payload.

**Undo.** Snapshots are kept in `<data dir>/agent/checkpoints/<run_id>/`. Undo detects conflicts, and `force: true` lets it go ahead past them.

**Skills.** Skills are read from `<project>/skills/*.md`, `~/.localrag/skills` (`agent.skills_user_dir`), and the built-in skills. Frontmatter keys: `name`, `description` and `when_to_use`.

**Roles.** Each role (planner, explorer, editor, reviewer) is set under `agent.roles.<role>` with `backend`, `model`, `base_url` and `fallback`. `agent.allow_mlx_swap` is off by default.

**Backends.** The `openai` backend accepts only loopback URLs. Hosted providers are not enabled.

**Commands.** Commands are allowed, asked for, or refused by the tiers in `agent.commands`. Commands run under `sandbox-exec` with no network. Writes are allowed only under the project and a tmp dir. Project code runs without approval only when its files match the trusted content hashes; see [Security](security.md#in-app-agent-what-runs-without-approval) for the trust ledger, the read policy and the flag rules.

**Never touched.** The data dir, `.git/`, secrets, virtualenvs and dependency folders.

**MLX one-model note.** MLX holds one model at a time. With `allow_mlx_swap` off, roles use the loaded model. With it on, a role may load another cached MLX model; swaps run one at a time, and chat gets 409 `MODEL_BORROWED` during a swap.

**REST routes.** All routes are under `/api` and need the `X-LocalRAG-Token` header.

| Method & path | Body / query | 2xx response | Errors |
|---|---|---|---|
| `POST /agent/runs` | `{task: str 1..4000, mode?: "plan"\|"manual"\|"auto" (default agent.default_mode), max_steps?: int 1..100}` | 201 `{run_id, status, mode}` | 422 validation; 423 `AGENT_PAUSED_TRAINING`; 503 `MODEL_NOT_READY` (default role on mlx and engine not ready); 400 `BACKEND_NOT_LOCAL`/`BACKEND_CONFIG`; 400 `WORKSPACE_INVALID`; 409 `AGENT_BUSY` |
| `GET /agent/runs` | `?limit=1..200 (50)` | 200 `{runs: [run summary]}` | 422 |
| `GET /agent/runs/{run_id}` | | 200 `{run, pending, checkpoint, live}` | 404 `RUN_NOT_FOUND` |
| `GET /agent/runs/{run_id}/events` | `?after=int≥0 (0)&follow=0\|1 (1)`; header `Last-Event-ID` overrides `after` when follow=1 | follow=1: `text/event-stream`; follow=0: 200 `{events: [...], status, last_seq}` | 404 `RUN_NOT_FOUND` |
| `POST /agent/runs/{run_id}/decisions` | `{action_id: str 1..64, choice: "approve"\|"reject", hunks?: list[int] (≤64), note?: str ≤500}` | 200 `{action_id, status}` | 404 `RUN_NOT_FOUND`/`ACTION_NOT_FOUND`; 409 `ACTION_RESOLVED`/`RUN_FINISHED`; 400 `BAD_HUNKS`; 422 |
| `POST /agent/runs/{run_id}/mode` | `{mode}` | 200 `{mode}` | 404; 409 `RUN_FINISHED`; 422 |
| `POST /agent/runs/{run_id}/cancel` | | 200 `{status}` | 404 |
| `POST /agent/runs/{run_id}/resume` | | 200 `{run_id, status}` | 404; 409 `RUN_NOT_RESUMABLE`/`AGENT_BUSY`; 503 `MODEL_NOT_READY` |
| `POST /agent/runs/{run_id}/discard` | | 200 `{status: "discarded"}` | 404; 409 `RUN_LIVE` |
| `POST /agent/runs/{run_id}/undo` | `{force?: bool=false}` | 200 `{restored, removed, conflicts}` | 404 `RUN_NOT_FOUND`/`NO_CHECKPOINT`; 409 `RUN_LIVE`/`UNDO_CONFLICT` (details.conflicts)/`ALREADY_UNDONE` |
| `GET /agent/skills` | | 200 `{skills: [{name, description, when_to_use, origin}], warnings: [str]}` | |
| `GET /agent/settings` | | 200 `{default_mode, modes: ["plan","manual","auto"], roles: {role: label}, commands: {allow, ask}, verify_argv, budgets, sandbox: bool}` | |
| `GET /agent/audit` | `?run_id=&limit=1..500 (100)` | 200 `{entries: [...]}` | 422 |
| `POST /agent/run` (kept, compatibility) | `{task, mode?, max_steps?: 1..100}` | `text/event-stream` of the new run's events until `stopped` | same as `POST /agent/runs` |

**Homebrew notes.**

- (a) Set `agent.project_root` in `<data dir>/config.local.yaml`. Otherwise starting a run returns 400 `WORKSPACE_INVALID`.
- (b) The Homebrew install has no pytest in the app's Python, so auto-mode verification fails and auto edits are never applied. Use manual mode, or run from source with `uv sync --extra dev`.
