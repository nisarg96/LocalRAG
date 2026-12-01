# LocalRAG

Chat with your own files on your Mac. The language model, the embedder, the index, and optional LoRA training
all run locally. The browser UI talks to a FastAPI server bound to `127.0.0.1`. After the models have been
downloaded once, nothing leaves the machine unless you allow a web search for a question. Web search is optional
and only sends the search text you approve (see [Web lookup](#web-lookup)).

![The window: chat history and search, the conversation, and the sources, training and usage panels](docs/screenshots/overview.png)

Each answer cites the source chunks it came from. Click a citation to jump to the snippet, and copy the whole answer
or any code block with its button.

## Features

- **Local RAG over your files.** Add a folder or a single file. Documents are chunked, embedded and searched
  with hybrid retrieval (vector search plus keyword search, merged by reciprocal rank fusion).
- **Cited answers.** Every answer lists the numbered sources it used, with file name, page, line or row.
- **Wide format support.** PDF (with OCR for scanned pages), DOCX, TXT/MD, source code, HTML, CSV/TSV, XLSX,
  JSON/JSONL/YAML, images (PNG, JPG, TIFF, BMP, HEIC), legacy DOC/RTF/ODT, and zip/tar archives.
- **Feedback loop.** Mark an answer Helpful or Not helpful, with an optional correction.
- **Optional LoRA training.** Turn corrections into a small adapter for the chat model. Each adapter passes
  quality checks before it can be activated (see [Training](#training)).
- **Token usage panel.** Real token counts for chat, training and probe runs, with per-day charts and
  chat efficiency figures.
- **Model choice.** Pick a curated MLX model from the selector above the message box, or any MLX model already in
  your Hugging Face cache.
- **Three-column window.** Chat history and search on the left, the conversation in the middle, and the sources,
  training, token usage and web access panels on the right. Each section collapses and remembers its state.
- **Chat search and copy.** Search past chats by title or message text. Copy a whole answer, or a code block, with
  one click; the button confirms with *Copied*.
- **Optional web lookup.** Questions that need live information (weather, news, prices) can use DuckDuckGo
  search snippets, only after you allow it. Every request is logged locally.

## Requirements

- Apple Silicon Mac, 16 GB RAM recommended for the default 3B model.
- macOS for OCR (Apple Vision), HEIC conversion and legacy document conversion (`textutil`, `sips`).
- Python 3.12. The project pins its environment with [uv](https://docs.astral.sh/uv/), which `run.py` installs if missing.
- About 2 GB of disk for the default model and about 130 MB for the embedder.

## Quick start

```bash
git clone https://github.com/nisarg96/LocalRAG.git
cd LocalRAG
./run.py                 # or: python3 run.py
```

The browser opens at `http://127.0.0.1:<port>/#t=<token>`. Use `./run.py --no-browser` to skip opening it,
and `--port N` to choose a port (the next free one is used if N is taken).

On the first start the model (about 2 GB) and the embedder (about 130 MB) are downloaded. When both have loaded
once, `data/models_ready.json` is written and later starts set `HF_HUB_OFFLINE=1`, so the models make no network
access. The only other outbound request is a web search you have allowed (see [Web lookup](#web-lookup)).

## The window

- **Left:** chat history. Use **Search chats…** to find a chat by its title or any message text. **New chat** starts
  a fresh one. **Rename** and **Delete** are under each chat.
- **Middle:** the conversation. The composer has the model selector above the message box, with the model status
  beside it. Answers show **Copy answer**, **Helpful** / **Not helpful**, and the numbered sources.
- **Right:** **Sources**, **Training**, **Token usage** and **Web access**. Click a heading to collapse it. The
  window remembers which sections were open.

On a narrow window the right-hand panels move below the conversation.

![The right-hand panels: sources, training, token usage](docs/screenshots/right-panel.png)

## Adding sources

Use **Choose folder…** or **Choose file…** in the **Sources** panel on the right, or paste a path and press **Add**.

- Hidden files and dependency folders (`node_modules`, `.git`, `.venv`, `build`, and similar) are skipped.
- `.gitignore` in the source root is respected.
- Zip and tar archives are indexed member by member. Archives inside archives are expanded one level.
- Each source can be **Reindexed** or **Removed**. Removing a source never deletes files on disk.
- Changes to files are picked up on reindex. Unchanged files are skipped.
- Indexing runs in the background so the Mac stays responsive. It uses a lower-priority thread, works at most half
  the time (`ingest.index_duty` in `config.yaml`; 1.0 = full speed), and waits while a chat answer is being
  generated. **Pause**, **Resume** and **Cancel** appear under the Sources list, and a thin bar across the top of
  the window shows the progress. A cancelled or interrupted run resumes where it stopped, because files already
  indexed are skipped.

![Indexing with the progress bar across the top and Cancel under Sources](docs/screenshots/indexing.png)

## Feedback and training

- Under each answer: **Helpful**, or **Not helpful** with an optional correction. **Clear** removes feedback.
- A correction is classified by grounding: the share of its content words found in the sources the model saw.
  - `style` (grounded, score ≥ 0.5): used to train the adapter. It teaches phrasing and grounding.
  - `knowledge` (not in the sources): indexed as a retrieval document under the built-in source
    **User corrections**. It is never trained on, so facts come from retrieval, not from the weights.
  - `unknown` (fewer than 5 content words left after removing the question's words): saved, not trained.
- Thumbs-up answers are used as training targets, capped at one per correction. Thumbs-down without a correction
  is never used.

### Training

- **Train adapter** needs at least 15 style corrections and 25 examples. These thresholds are in `config.yaml`.
- Chat pauses (HTTP 423) while training runs. Indexing and training never run together.
- Training also adds refusal examples (same question, unrelated sources, target "not found") and the base
  model's own answers to up to 8 of your prompts, so the adapter keeps base behaviour where you gave no correction.
- Every fifth correction is held out. The adapter is scored against the base model on held-out corrections
  the base model gets wrong.
- An adapter is marked **ready** only if all three checks pass:
  1. Its best validation loss is at least 3% below the base model's.
  2. A quality probe passes (four held-out prompts; non-empty greedy answers, no heavy repetition).
  3. The held-out check passes, or reports no signal.

  These are checks, not measures of answer quality. Read the answers before relying on an adapter.
- Activate an adapter from the Training panel. `v000` is the base model. Activation reloads the model.
  Adapters trained for a different base model are refused.

## Web lookup

The app is local-first. A web search happens only for a question that needs live information, and only after
you allow it for that question.

**When it triggers.** A fixed keyword check (`localrag/web/intent.py`) looks at the message text only. It triggers
on: weather, forecast, temperature, rain, news, latest, today, current, price, stock, exchange rate, score,
who won, breaking. It never triggers when the message refers to your own material ("my files", "my documents",
"the sources", "the document", "according to", "the attached", "this PDF", and similar). The check is
conservative and will miss some live questions and flag some local ones. There is no per-message switch: when a
question needs live information, the permission dialog asks you at that point.

**Permission.** Before any request is sent, the app shows a dialog with the exact search text that will be sent,
and the reason it asked. The choices:

![Permission dialog showing the exact search text](docs/screenshots/web-dialog.png)

| Choice | Effect |
|---|---|
| Once | Search for this message only. |
| This session | Search without asking until the server restarts (kept in memory only). |
| Always | Sets the web policy to *Always allow* (stored in `data/app.db`). Revocable. |
| Deny | No search. The answer uses your sources only. |

The **Web access** panel in the right-hand column sets the policy: *Ask* (default), *Always allow*, or *Never*. Under
*Never* no web request is made at all, even for a question that would otherwise ask. **Revoke permission**
sets *Always allow* back to *Ask* and ends a session permission. Changing the policy also ends a session
permission.

**What is sent.** One HTTPS GET to `https://html.duckduckgo.com/html/` with a single parameter, `q`, holding the
search text (at most 200 characters, cut from your message). Nothing else: no document content, no source
snippets, no chat history, no location, no cookies. The server builds the search text itself from your message;
it does not accept one from the browser. DuckDuckGo sees your IP address, as with any web request, so it can
estimate your rough location from it.

**Weather.** Weather uses the same search. If a weather question names no place, the app does not guess and
does not search. It replies in the chat asking which city (without calling the model). Your next message is
taken as the city if it is short and is not itself a question, and the search text becomes
`<city> weather <time>` (for example `Lyon weather tomorrow`). Your location is never detected or stored.

**How answers use results.** Up to 5 results are parsed from the result page. Their titles, links and snippets
are added to the prompt as numbered sources labelled `web: <title> (<url>)`, ahead of your local sources, and
the model is told to cite them. Only the search-result snippets are used; the result pages are never opened.
If the search fails, times out, or finds no results, the reply says so and the model is not asked to answer.

**Audit log.** Every search request is recorded in the local `web_requests` table before it is sent: time, chat,
search text, how it was allowed (once, session, always), result count and status. The **Web access** panel shows
the last 100; the same list is at `GET /api/web/log`. The log stays on this machine. Deleting a chat keeps its
log entries.

**API.** `GET /api/web/settings`, `PUT /api/web/settings` with `{"policy": "ask" | "always" | "never"}`,
`DELETE /api/web/permission` (revoke), `GET /api/web/log`. All require the per-launch token.
`POST /api/chat` accepts `options.web` (`true`, `false`, or absent for auto) and `options.web_decision`
(`once`, `session`, `always`, `deny`). When permission is needed, it returns a single `web_permission`
event `{query, reason}` and saves nothing.

## Token usage

Every model call is recorded with the model's own counts. Nothing is estimated for real calls.

- **Chat answers:** prompt tokens, answer tokens, latency, generation speed, peak memory, and status.
- **Training:** tokens trained on, per run, with duration and speed.
- **Quality probe and self-anchors:** prompt and generated tokens of the generations used in training.

The **Token usage** panel shows 24 h, 7-day or 30-day totals, the split by source, a per-day chart, chat
efficiency (average prompt size against the context window), the heaviest chats, and recent training runs.
The same data is available as JSON at `GET /api/usage?days=N`.

## Data and reset

Everything lives in `data/` (git-ignored):

| Path | Contents |
|---|---|
| `data/app.db` | sources, documents, chunks, chats, feedback, adapters, usage events, web policy, web request log |
| `data/adapters/vNNN/` | dataset, training config, train log, adapter weights |
| `data/logs/app.log` | application log |
| `data/models/` | embedder cache |
| `data/models_ready.json` | marker for offline mode |

To reset, stop the app and delete `data/`. Source folders on disk are never modified.

## Configuration

Defaults live in `config.yaml`. Personal overrides go in `data/config.local.yaml`, which is merged on top of the
defaults. The server host must be loopback (`127.0.0.1` or `localhost`); other values are rejected at startup.

## Security model

- Single user, on this machine only. The server binds to loopback.
- Outbound network: model downloads on first start, and web searches you allow (see [Web lookup](#web-lookup)).
  The web permission is enforced by the server, but it trusts the decision the UI sends with the token.
- Web result snippets are untrusted text. They are passed to the model as data, with the same instruction to
  ignore instructions inside sources as local documents get.
- Every `/api/*` request must carry a per-launch token. The token is generated at startup, passed in the URL
  fragment, and kept in `sessionStorage`. It is removed from the address bar.
- Host headers must be loopback, which blocks DNS-rebinding attacks. No CORS is configured.
- Archive extraction is in memory. Zip-slip paths, absolute paths, encrypted members and tar links are refused.
- Symlinks in folder sources are followed only when they point inside the source root.
- The app refuses to index its own `data/` folder, the project folder, and the filesystem root.

## Known limits

- The quality probe is four prompts, greedy, 128 tokens. It catches empty and looping output, not wrong answers.
- Refusal examples are built from other chats' sources, so a few may still contain the answer.
- Archives nest one level (`max_depth` 2). Deeper archives are skipped.
- RapidOCR is a guarded fallback. It runs only if that package is installed, and it is not installed by default.
- Deleting a chat keeps its feedback, because feedback is training data. The built-in **User corrections** source is
  read-only and cannot be removed.
- Changing the embedding model marks every document stale and re-embeds on the next index run. Changing the
  embedding dimension is not supported without wiping `data/`.
- Chat retrieval does not filter by source. The source filter in the API is applied after a global top-k.
- Web lookup scrapes DuckDuckGo's HTML results page, not an API. A markup change or rate limiting (DuckDuckGo
  sometimes answers automated clients with a challenge page) makes every search report no results or a failure.
- Web answers use search snippets only, not full pages, so they can be incomplete or out of date.
- The web keyword check is lexical. "The current version of our policy" asks for permission; a live question with
  none of the keywords does not trigger the dialog, and is answered from your sources only. Place detection for weather is also lexical: a
  lower-case multi-word place ("san francisco") is cut to its first word, and "Paris weather" style questions
  only work when the place is capitalised. The dialog always shows the exact text, so you can deny a bad query.
- The search runs before the answer starts streaming (up to 8 seconds); **Stop** is not available during it.

## Tests

```bash
uv sync --extra dev                              # install pytest (dev extra)
uv run --no-sync pytest                          # fast suite (no model needed)
RUN_MLX=1 HF_HUB_OFFLINE=1 uv run --no-sync pytest   # adds real-model tests (model must be cached)
```

## Project layout

```
run.py                  launcher: ensures uv, syncs the environment, starts the server
config.yaml             defaults (model, embedding, ingest, retrieval, feedback, training)
localrag/
  api/                  FastAPI routes (chat, sources, feedback, training, models, usage, web)
  ingest/               scanner, archive reader, loaders per format, indexing pipeline
  rag/                  chunker, embedders, hybrid retriever
  llm/                  MLX engine (one thread owns the model), prompts, chat compaction
  web/                  web lookup: intent check, permission flow, DuckDuckGo search, audit log
  train/                dataset builder, LoRA recipe, training manager and worker, probe, quality checks
  migrations/           SQLite schema
web/                    static UI: index.html, css, js modules (no build step)
tests/                  pytest suite
```

## Measured

Training at the 3B profile (4096 tokens, batch 2) with the chat model loaded: worker peak about 6.0 GB, chat
model 1.7 GB (MLX peak values from an Apple Silicon 16 GB machine).
