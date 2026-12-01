"""Local model catalogue: curated MLX models plus any MLX model already in the Hugging Face cache."""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path

CURATED = [
    {"id": "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "label": "Qwen 2.5 1.5B (fastest, weakest)", "context_window": 32768},
    {"id": "mlx-community/Qwen2.5-3B-Instruct-4bit", "label": "Qwen 2.5 3B (default)", "context_window": 32768},
    {"id": "mlx-community/Llama-3.2-3B-Instruct-4bit", "label": "Llama 3.2 3B", "context_window": 131072},
    {"id": "mlx-community/Qwen2.5-7B-Instruct-4bit", "label": "Qwen 2.5 7B (better, needs ~6 GB RAM for chat)", "context_window": 32768},
]


def hub_cache_dir() -> Path:
    base = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    return Path(base)


def is_cached(model_id: str) -> bool:
    """True when the model's snapshot folder exists in the local Hugging Face cache (no network)."""
    org, _, name = model_id.partition("/")
    snaps = hub_cache_dir() / f"models--{org}--{name}" / "snapshots"
    return snaps.is_dir() and any(snaps.iterdir())


def cached_mlx_models() -> list[str]:
    root = hub_cache_dir()
    if not root.is_dir():
        return []
    out = []
    for d in root.glob("models--mlx-community--*"):
        name = d.name[len("models--mlx-community--"):]
        if any(tag in name.lower() for tag in ("bge", "embed", "minilm")):
            continue  # embedding models are not chat models
        if (d / "snapshots").is_dir() and any((d / "snapshots").iterdir()):
            out.append("mlx-community/" + name)
    return sorted(out)


_download_lock = threading.Lock()
_download_depth = 0
_saved_offline: tuple[str | None, bool] | None = None


@contextmanager
def allow_download():
    """Lift offline mode for the duration of a model download, then restore it.

    The app sets HF_HUB_OFFLINE after the first successful start so nothing leaves the machine. Switching to a
    model that is not cached yet is an explicit user action, so the download is allowed for that load only.
    Nested or overlapping uses restore the original value only when the last one exits.
    """
    import huggingface_hub.constants as hub

    global _download_depth, _saved_offline
    with _download_lock:
        if _download_depth == 0:
            _saved_offline = (os.environ.get("HF_HUB_OFFLINE"), hub.HF_HUB_OFFLINE)
        _download_depth += 1
        os.environ["HF_HUB_OFFLINE"] = "0"
        hub.HF_HUB_OFFLINE = False
    try:
        yield
    finally:
        with _download_lock:
            _download_depth -= 1
            if _download_depth == 0 and _saved_offline is not None:
                old_env, old_flag = _saved_offline
                _saved_offline = None
                hub.HF_HUB_OFFLINE = old_flag
                if old_env is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = old_env


def options(current: str) -> list[dict]:
    seen: dict[str, dict] = {}
    for m in CURATED:
        seen[m["id"]] = {**m, "cached": is_cached(m["id"])}
    for mid in cached_mlx_models():
        if mid not in seen:
            seen[mid] = {"id": mid, "label": mid.split("/", 1)[1] + " (cached)", "context_window": 32768,
                         "cached": True}
    if current not in seen:
        seen[current] = {"id": current, "label": current.split("/", 1)[-1] + " (current)",
                         "context_window": 32768, "cached": is_cached(current)}
    return sorted(seen.values(), key=lambda m: (m["id"] != current, m["id"]))
