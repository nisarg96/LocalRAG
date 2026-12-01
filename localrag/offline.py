"""Offline mode. After the models have loaded once, later starts set HF_HUB_OFFLINE=1 so nothing
leaves the machine. Importing this module must not import huggingface_hub (it reads the env var at import)."""
from __future__ import annotations

import json
import os
from pathlib import Path

MARKER_NAME = "models_ready.json"


def marker_path(data_dir: Path) -> Path:
    return data_dir / MARKER_NAME


def cache_dir_for_embedder(data_dir: Path) -> Path:
    return data_dir / "models" / "fastembed"


def write_marker(data_dir: Path, model_id: str, embedding_id: str) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    marker_path(data_dir).write_text(
        json.dumps({"model": model_id, "embedding": embedding_id}, indent=2), encoding="utf-8"
    )


def marker_matches(data_dir: Path, model_id: str, embedding_id: str) -> bool:
    try:
        data = json.loads(marker_path(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("model") == model_id and data.get("embedding") == embedding_id


def apply_offline_env(data_dir: Path, model_id: str, embedding_id: str) -> bool:
    """Set HF_HUB_OFFLINE=1 when both models were loaded before. Returns True if offline mode was enabled."""
    if marker_matches(data_dir, model_id, embedding_id):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        return True
    return False
