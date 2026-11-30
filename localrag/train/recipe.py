"""Training recipe: profile choice, iteration count, and the mlx_lm lora config written per adapter version."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import yaml

from localrag.config import Settings, TrainProfile

LORA_KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]


def profile_for(settings: Settings) -> TrainProfile:
    tc = settings.training
    name = tc.profile
    if name == "auto":
        name = "7b" if re.search(r"(?<![0-9.])(7|8|13|14)B", settings.model.id, re.IGNORECASE) else "3b"
    if name not in tc.profiles:
        raise ValueError(f"unknown training profile: {name}")
    return tc.profiles[name]


def batch_size_for(profile: TrainProfile) -> int:
    return 1 if profile.max_seq_length > 4096 or profile.num_layers <= 8 else 2


def iters_for(n_train: int, batch: int, profile: TrainProfile) -> int:
    raw = math.ceil(profile.epochs * max(n_train, 1) / batch)
    return max(profile.min_iters, min(profile.max_iters, raw))


def lora_config(settings: Settings, data_dir: Path, adapter_dir: Path, n_train: int) -> dict[str, Any]:
    p = profile_for(settings)
    batch = batch_size_for(p)
    iters = iters_for(n_train, batch, p)
    every = max(10, iters // 10)
    return {
        "model": settings.model.id,
        "train": True,
        "data": str(data_dir),
        "adapter_path": str(adapter_dir),
        "fine_tune_type": "lora",
        "num_layers": p.num_layers,
        "batch_size": batch,
        "iters": iters,
        "learning_rate": p.learning_rate,
        "max_seq_length": p.max_seq_length,
        "grad_checkpoint": True,
        "mask_prompt": True,
        "steps_per_report": 5,
        "steps_per_eval": every,
        "save_every": every,
        "val_batches": -1,
        "seed": settings.training.seed,
        "lora_parameters": {"rank": p.rank, "scale": p.scale, "dropout": p.dropout, "keys": LORA_KEYS},
        "hyperparams": {"profile": "3b" if p.num_layers > 8 else "7b", "batch_size": batch, "iters": iters,
                        "learning_rate": p.learning_rate, "rank": p.rank, "scale": p.scale,
                        "max_seq_length": p.max_seq_length},
    }


def write_config(cfg: dict[str, Any], path: Path) -> None:
    # "hyperparams" is our own record, not an mlx_lm key; keep it out of the file mlx_lm reads.
    runnable = {k: v for k, v in cfg.items() if k != "hyperparams"}
    path.write_text(yaml.safe_dump(runnable, sort_keys=False), encoding="utf-8")
