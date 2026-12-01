# Troubleshooting

## First-start download

The first start downloads the model and the embedder. The web page shows the progress: per-file progress, the overall percent and a status line. If a download fails, the panel shows the error and a **Retry** button. Retry restarts the load. It does not change your model choice or deactivate adapters.

The progress `offline` value is true when `HF_HUB_OFFLINE` was in effect for that run, which means no network was used.

## Download stalls

The launcher sets `HF_HUB_DISABLE_XET=1` by default. If a download stalls, check that the variable has not been set to another value in your environment.

## brew install fails

Installing needs a network connection. To see the full log, run:

```bash
brew install --verbose nisarg96/localrag/localrag
```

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
