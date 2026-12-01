# Configuration

## Data and reset

Everything lives in `data/` (git-ignored):

| Path | Contents |
|---|---|
| `data/app.db` | sources, documents, chunks, chats, feedback, adapters, usage events, web policy, web request log |
| `data/adapters/vNNN/` | dataset, training config, train log, adapter weights |
| `data/logs/app.log` | application log |
| `data/models/` | embedder cache |
| `~/Library/Application Support/LocalRAG` | The same folder under a Homebrew install, in place of `data/`. |
| `data/models_ready.json` | marker for offline mode |


To reset, stop the app and delete `data/`. Source folders on disk are never modified.

Under Homebrew the folder is `~/Library/Application Support/LocalRAG`, overridable with `LOCALRAG_DATA_DIR`.

## Configuration

Defaults live in `config.yaml`. Personal overrides go in `data/config.local.yaml`, which is merged on top of the
defaults. The server host must be loopback (`127.0.0.1` or `localhost`); other values are rejected at startup.

The `agent:` keys for the in-app coding agent are described in [agents.md](agents.md).
