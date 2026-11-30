"""Embedders. FastEmbed (ONNX, bge-small) for real use; a deterministic hash embedder for tests."""
from __future__ import annotations

import hashlib
import re
import threading
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed_docs(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


class HashEmbedder:
    """Bag-of-words hashing into `dim` buckets. Deterministic; for tests only."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        return v

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])[0]


class FastEmbedEmbedder:
    def __init__(self, model_id: str, dim: int, batch_size: int, query_prefix: str, cache_dir: str | None = None):
        self.model_id = model_id
        self.cache_dir = cache_dir
        self.dim = dim
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self._model = None

    def _m(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_id, cache_dir=self.cache_dir)
        return self._model

    def _check(self, arr: np.ndarray) -> np.ndarray:
        if arr.shape[-1] != self.dim:
            raise ValueError(f"embedding dim {arr.shape[-1]} != configured {self.dim}")
        return arr

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        arr = np.array(list(self._m().embed(texts, batch_size=self.batch_size)), dtype=np.float32)
        return _normalize(self._check(arr))

    def embed_query(self, text: str) -> np.ndarray:
        arr = np.array(list(self._m().embed([self.query_prefix + text])), dtype=np.float32)
        return _normalize(self._check(arr))[0]


class MlxEmbedder:
    """The same bge-small weights as FastEmbedEmbedder, run on the Mac GPU with MLX.

    Pooling is the first token (CLS), as bge expects. Output matches the CPU embedder (cosine 1.0000 in a
    check on 24 chunks), so existing indexes stay valid. Roughly 5x faster than CPU ONNX on the test machine.
    """

    def __init__(self, model_id: str, dim: int, batch_size: int, query_prefix: str, batch_tokens: int = 0):
        self.model_id = model_id
        self.dim = dim
        self.batch_size = batch_size
        # Cap on padded tokens per batch (texts x longest). Peak GPU memory follows this, not the text count:
        # on code chunks (about 320-470 tokens) 8 per batch peaked near 1.8 GB, 4 near 1.1 GB, same speed.
        self.batch_tokens = batch_tokens
        self.query_prefix = query_prefix
        self._model = None
        self._tok = None
        self._lock = threading.Lock()   # the indexer and chat retrieval share one model

    def _load(self):
        if self._model is None:
            from mlx_embeddings import load

            self._model, self._tok = load(self.model_id)
        return self._model, self._tok

    def _batches(self, lengths: list[int]) -> list[list[int]]:
        """Group text indexes shortest first. Each batch holds at most batch_size texts and, when
        batch_tokens is set, at most batch_tokens padded tokens (a single long text always fits alone)."""
        out: list[list[int]] = []
        cur: list[int] = []
        for i in sorted(range(len(lengths)), key=lengths.__getitem__):
            full = len(cur) >= self.batch_size or (
                self.batch_tokens and (len(cur) + 1) * lengths[i] > self.batch_tokens)
            if cur and full:
                out.append(cur)
                cur = []
            cur.append(i)
        if cur:
            out.append(cur)
        return out

    def _encode(self, texts: list[str], release: bool = False) -> np.ndarray:
        import mlx.core as mx

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        # The lock is held per batch, not per call, so a chat query waits for one batch at most while a
        # large document is being indexed. Load and tokenize under it too: two loads would hold the model
        # twice, and the fast tokenizer is not safe to call from two threads at once.
        with self._lock:
            model, tok = self._load()
            ids = tok(texts, truncation=True, max_length=512)["input_ids"]
            pad = tok.pad_token_id or 0
        for idx in self._batches([len(x) for x in ids]):
            width = max(len(ids[i]) for i in idx)
            input_ids = np.full((len(idx), width), pad, dtype=np.int64)
            mask = np.zeros((len(idx), width), dtype=np.int64)
            for row, i in enumerate(idx):
                input_ids[row, :len(ids[i])] = ids[i]
                mask[row, :len(ids[i])] = 1
            with self._lock:
                hidden = model(input_ids=mx.array(input_ids), attention_mask=mx.array(mask)).last_hidden_state
                cls = hidden[:, 0, :]
                cls = cls / mx.sqrt(mx.sum(cls * cls, axis=1, keepdims=True))
                mx.eval(cls)
                out[idx] = np.array(cls, dtype=np.float32)
                if release:
                    mx.clear_cache()  # hand back the batch's GPU buffers before the next one
        return self._check(out)

    def _check(self, arr: np.ndarray) -> np.ndarray:
        if arr.shape[-1] != self.dim:
            raise ValueError(f"embedding dim {arr.shape[-1]} != configured {self.dim}")
        return arr

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode(texts, release=True)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]


MLX_MODEL_FOR = {"BAAI/bge-small-en-v1.5": "mlx-community/bge-small-en-v1.5-bf16"}


def make_embedder(cfg, cache_dir: str | None = None) -> Embedder:
    if cfg.backend == "hash":
        return HashEmbedder(cfg.dim)
    if cfg.backend == "mlx":
        model = MLX_MODEL_FOR.get(cfg.id)
        if model is None:
            raise ValueError(f"no MLX conversion configured for {cfg.id}; use backend: fastembed")
        return MlxEmbedder(model, cfg.dim, cfg.batch_size, cfg.query_prefix, batch_tokens=cfg.batch_tokens)
    if cfg.backend == "fastembed":
        return FastEmbedEmbedder(cfg.id, cfg.dim, cfg.batch_size, cfg.query_prefix, cache_dir=cache_dir)
    raise ValueError(f"unknown embedding backend: {cfg.backend}")
