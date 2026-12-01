# Install

## Install with Homebrew

Add the tap, check the formula, trust it, then install.

### Tap, inspect, trust and install

Add the tap:

```bash
brew tap nisarg96/localrag
```

Check the formula before trusting it. Its `url` must be a tagged release of github.com/nisarg96/LocalRAG, and its `sha256` must match the one in that release's notes:

```bash
grep -E '^ *(url|sha256) ' "$(brew --repository nisarg96/localrag)/Formula/localrag.rb"
```

Trust the formula so Homebrew will load it:

```bash
brew trust --formula nisarg96/localrag/localrag
```

Install:

```bash
brew install nisarg96/localrag/localrag
```

Install downloads Python packages pinned in `uv.lock`, so it needs a network connection.

On Homebrew versions without `brew trust`, skip the trust step.

### What trust means

The formula is Ruby code that Homebrew runs. Trusting allows that code to load. Homebrew checks the tarball's sha256, and uv checks every wheel hash in uv.lock.

### Upgrade

```bash
brew upgrade localrag
```

### Uninstall

Run these three commands in order:

```bash
brew uninstall localrag
```

```bash
brew untrust --formula nisarg96/localrag/localrag
```

```bash
brew untap nisarg96/localrag
```

What stays after uninstall: the data folder `~/Library/Application Support/LocalRAG` (set `LOCALRAG_DATA_DIR` to use another folder) and the Hugging Face cache `~/.cache/huggingface/hub`. `brew uninstall` does not remove them.

## Requirements

- Apple Silicon Mac, 16 GB RAM recommended for the default 3B model.
- macOS for OCR (Apple Vision), HEIC conversion and legacy document conversion (`textutil`, `sips`).
- Python 3.12. The project pins its environment with [uv](https://docs.astral.sh/uv/), which `run.py` installs if missing.
- About 2 GB of disk for the default model and about 130 MB for the embedder.

## Run from source

```bash
git clone https://github.com/nisarg96/LocalRAG.git
cd LocalRAG
./run.py                 # or: python3 run.py
```

The browser opens at `http://127.0.0.1:<port>/#t=<token>`. Use `./run.py --no-browser` to skip opening it,
and `--port N` to choose a port (the next free one is used if N is taken).

On the first start the model (about 2 GB) and the embedder (about 130 MB) are downloaded. When both have loaded
once, `data/models_ready.json` is written and later starts set `HF_HUB_OFFLINE=1`, so the models make no network
access. The only other outbound request is a web search you have allowed (see [Web lookup](web-lookup.md)).
