# LocalRAG: private document chat on your Mac

LocalRAG is a local RAG (retrieval-augmented generation) app for private document chat on Apple Silicon Macs. It indexes your folders and files, answers questions with cited sources, and runs the language model, the embedder and the index on your Mac with MLX. After the one-time model download it works offline: nothing leaves the machine unless you allow a web search for a question. Install it with Homebrew and chat with your PDFs, notes, code and spreadsheets in the browser.

Agents: read [docs/llms.txt](docs/llms.txt) first.

Requirements: Apple Silicon Mac (M1 or later), macOS 14 Sonoma or later, Homebrew, about 2.2 GB of disk for the models, 16 GB RAM recommended.

## Install with Homebrew

### 1. Tap and trust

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

### 2. Install

```bash
brew install nisarg96/localrag/localrag
```

Install downloads Python packages pinned in `uv.lock`, so it needs a network connection.

## Start

Start LocalRAG and open it in your browser:

```bash
localrag start
```

Start without opening a browser (the address is printed):

```bash
localrag start --no-browser
```

On the first start the model (about 2 GB) and the embedder (about 130 MB) download, with progress shown at the top of the window. Later starts are offline.

Show the installed version:

```bash
localrag --version
```

## Documentation

Everything else is in [docs/](docs/index.md): [install and run from source](docs/install.md), [usage](docs/usage.md), [configuration and data](docs/configuration.md), [web lookup](docs/web-lookup.md), [feedback and training](docs/training.md), [security](docs/security.md), [troubleshooting](docs/troubleshooting.md), [architecture](docs/architecture.md), [development](docs/development.md), [for AI agents](docs/agents.md).

## License

MIT. See [LICENSE](LICENSE).
