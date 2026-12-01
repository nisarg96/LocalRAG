"""JSON, JSON Lines and YAML loader: flattened to 'path: value' lines so each value is searchable."""
from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from localrag.ingest.loaders import LoadSkip, Segment, decode_text

MAX_OUTPUT_RATIO = 50          # flattened text may be at most 50x the input size ...
MIN_OUTPUT_BUDGET = 1_000_000  # ... with a floor so small files with long key paths still load


def _flatten(obj: Any, path: str) -> Iterator[str]:
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _flatten(value, f"{path}.{key}" if path else str(key))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _flatten(value, f"{path}[{i}]")
    elif obj is not None:
        yield f"{path or 'value'}: {obj}"


def load_structured(ext: str, data: bytes) -> list[Segment]:
    text = decode_text(data)
    if ext == ".jsonl":
        obj: Any = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif ext == ".json":
        obj = json.loads(text)
    else:
        import yaml

        obj = yaml.safe_load(text)
    budget = max(MIN_OUTPUT_BUDGET, MAX_OUTPUT_RATIO * len(data))
    lines: list[str] = []
    used = 0
    for line in _flatten(obj, ""):
        used += len(line) + 1
        if used > budget:
            raise LoadSkip("structured data expands too much (YAML aliases?)")
        lines.append(line)
    if not lines:
        raise LoadSkip("no values")
    return [Segment(text="\n".join(lines))]
