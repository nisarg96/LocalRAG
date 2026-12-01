# Architecture

## Project layout

```
run.py                  launcher: ensures uv, syncs the environment, starts the server
config.yaml             defaults (model, embedding, ingest, retrieval, feedback, training)
localrag/
  api/                  FastAPI routes (chat, sources, feedback, training, models, usage, web)
  api/routes_progress.py  GET /api/models/progress and POST /api/models/progress/retry
  ingest/               scanner, archive reader, loaders per format, indexing pipeline
  rag/                  chunker, embedders, hybrid retriever
  llm/                  MLX engine (one thread owns the model), prompts, chat compaction
  web/                  web lookup: intent check, permission flow, DuckDuckGo search, audit log
  train/                dataset builder, LoRA recipe, training manager and worker, probe, quality checks
  cli.py                command line: localrag start, localrag --version
  models_progress.py    model download progress tracker
  model_loader.py       the single model load path (startup, switch, retry)
  agent/                in-app coding agent: contracts, store, sandbox, edits, checkpoint, shadow, commands, skills and builtin_skills, backend, roles, protocol, toolset, prompts, context, search, subagents, approvals, runner, manager, wiring
  migrations/           SQLite schema
  migrations/005_agent.sql  agent run store
web/                    static UI: index.html, css, js modules (no build step)
web/js/download-progress.js  model download progress panel
web/css/progress.css         progress styles
web/js/agent.js              in-app agent client
web/js/agent_view.js         in-app agent view
tests/                  pytest suite
scripts/                release helper: scripts/release.sh
```

## Measured memory

Training at the 3B profile (4096 tokens, batch 2) with the chat model loaded: worker peak about 6.0 GB, chat
model 1.7 GB (MLX peak values from an Apple Silicon 16 GB machine).
