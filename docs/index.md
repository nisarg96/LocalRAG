# LocalRAG

LocalRAG is private document chat for your Mac: ask questions about your own files and get answers with cited sources.

## Overview

Chat with your own files on your Mac. The language model, the embedder, the index, and optional LoRA training
all run locally. The browser UI talks to a FastAPI server bound to `127.0.0.1`. After the models have been
downloaded once, nothing leaves the machine unless you allow a web search for a question. Web search is optional
and only sends the search text you approve (see [Web lookup](web-lookup.md)).

![The window: chat history and search, the conversation, and the sources, training and usage panels](screenshots/overview.png)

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
  quality checks before it can be activated (see [Training](training.md#training)).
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

## Documentation map

| File | What it covers |
|---|---|
| [install.md](install.md) | Homebrew install and trust, upgrade, uninstall, requirements, running from source |
| [usage.md](usage.md) | The window, adding sources, token usage |
| [training.md](training.md) | Feedback, corrections and optional LoRA training |
| [web-lookup.md](web-lookup.md) | Optional web search: permission, audit log, API |
| [configuration.md](configuration.md) | Data folder, reset, configuration files |
| [security.md](security.md) | The security model |
| [troubleshooting.md](troubleshooting.md) | First-start download, install failures, known limits |
| [architecture.md](architecture.md) | Project layout and measured memory |
| [development.md](development.md) | Tests, version bump policy, releasing |
| [agents.md](agents.md) | Guide for AI coding agents, and the in-app agent |
| [llms.txt](llms.txt) | Index of these docs for language models |
