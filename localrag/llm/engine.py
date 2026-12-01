"""MLX engine. One dedicated thread owns the model: load, generate, adapter swap, unload.

MLX streams are thread-bound, so every MLX call is marshalled onto `_thread`.
Callers get tokens through an asyncio queue via loop.call_soon_threadsafe.
"""
from __future__ import annotations

import asyncio
import gc
import logging
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger("localrag.engine")

STATES = ("downloading", "loading", "ready", "unloaded", "error")


REPETITION_PENALTY = 1.1
REPETITION_CONTEXT = 64
LOOP_WINDOW_WORDS = 60
LOOP_MIN_REPEATS = 4


def is_looping(text: str) -> bool:
    """True when some 4-word phrase appears LOOP_MIN_REPEATS times in the last LOOP_WINDOW_WORDS words."""
    words = text.split()[-LOOP_WINDOW_WORDS:]
    if len(words) < 4 * LOOP_MIN_REPEATS:
        return False
    counts: dict[tuple, int] = {}
    for i in range(len(words) - 3):
        gram = tuple(words[i:i + 4])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= LOOP_MIN_REPEATS:
            return True
    return False


class EngineBusy(RuntimeError):
    pass


@dataclass
class ModelState:
    state: str = "unloaded"
    model_id: str = ""
    adapter: str | None = None
    error: str | None = None
    peak_mem_gb: float = 0.0


@dataclass
class _Job:
    fn: Callable[[], Any]
    fut: asyncio.Future | None = None
    loop: asyncio.AbstractEventLoop | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    token_q: asyncio.Queue | None = None


_STOP = object()


class MlxEngine:
    """Real engine. Import of mlx happens inside the worker thread only."""

    def __init__(self, model_id: str, cache_limit_gb: float = 1.0, on_state: Callable[[ModelState], None] | None = None):
        self.model_id = model_id
        self.cache_limit_gb = cache_limit_gb
        self.state = ModelState(model_id=model_id)
        self._q: queue.Queue = queue.Queue()
        self._model = None
        self._tok = None
        self._adapter: str | None = None
        self._on_state = on_state or (lambda s: None)
        self._thread = threading.Thread(target=self._run, name="mlx-engine", daemon=True)
        self._thread.start()

    # ---- worker thread -------------------------------------------------
    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is _STOP:
                break
            job: _Job = item
            try:
                result = job.fn()
                self._resolve(job, result, None)
            except BaseException as exc:  # noqa: BLE001 - propagate to caller
                log.exception("engine job failed")
                self._resolve(job, None, exc)

    def _resolve(self, job: _Job, result: Any, exc: BaseException | None) -> None:
        if job.fut is None or job.loop is None:
            return
        def setter() -> None:
            if job.fut.done():
                return
            if exc is not None:
                job.fut.set_exception(exc)
            else:
                job.fut.set_result(result)
        job.loop.call_soon_threadsafe(setter)

    def _submit(self, fn: Callable[[], Any], loop: asyncio.AbstractEventLoop, cancel: threading.Event | None = None) -> asyncio.Future:
        fut = loop.create_future()
        self._q.put(_Job(fn=fn, fut=fut, loop=loop, cancel=cancel or threading.Event()))
        return fut

    def _set_state(self, **kw: Any) -> None:
        for k, v in kw.items():
            setattr(self.state, k, v)
        self._on_state(self.state)

    # ---- sync internals (run on worker thread only) ----------------------
    def _load_sync(self, adapter: str | None, adapter_path: str | None) -> None:
        import mlx.core as mx
        from mlx_lm import load

        mx.set_cache_limit(int(self.cache_limit_gb * (1 << 30)))
        self._set_state(state="loading", error=None)
        self._model = None
        self._tok = None
        gc.collect()
        mx.clear_cache()
        try:
            self._model, self._tok = load(self.model_id, adapter_path=adapter_path) if adapter_path else load(self.model_id)
        except BaseException as exc:
            # The old model is already released; report it, or /api/health would show 'loading' forever.
            self._set_state(state="error", error=str(exc)[:500], adapter=None)
            raise
        self._adapter = adapter
        self._set_state(state="ready", adapter=adapter, peak_mem_gb=round(mx.get_peak_memory() / 1e9, 2))

    def _unload_sync(self) -> None:
        import mlx.core as mx

        self._model = None
        self._tok = None
        gc.collect()
        mx.clear_cache()
        self._set_state(state="unloaded")

    def _generate_sync(self, messages: list[dict], max_tokens: int, temperature: float, top_p: float,
                       cancel: threading.Event, emit: Callable[[str], None]) -> dict[str, Any]:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        if self._model is None:
            raise RuntimeError("MODEL_NOT_READY")
        if cancel.is_set():
            return {"finish_reason": "cancelled", "tokens_out": 0}
        prompt = self._tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        sampler = make_sampler(temp=temperature, top_p=top_p)
        # A mild repetition penalty stops small models from copying their own earlier phrasing.
        processors = make_logits_processors(repetition_penalty=REPETITION_PENALTY,
                                            repetition_context_size=REPETITION_CONTEXT)
        finish = "stop"
        tokens_out = 0
        last = None
        text_so_far = ""
        for resp in stream_generate(self._model, self._tok, prompt, max_tokens=max_tokens, sampler=sampler,
                                    logits_processors=processors):
            last = resp
            if cancel.is_set():
                finish = "cancelled"
                break
            tokens_out += 1
            if resp.text:
                emit(resp.text)
                text_so_far += resp.text
                if is_looping(text_so_far):
                    finish = "repetition"
                    break
            if resp.finish_reason:
                finish = resp.finish_reason
        usage = {"tokens_in": getattr(last, "prompt_tokens", 0) or 0,
                 "prompt_tps": getattr(last, "prompt_tps", None),
                 "gen_tps": getattr(last, "generation_tps", None),
                 "peak_mem_gb": round(getattr(last, "peak_memory", 0.0) or 0.0, 3)}
        return {"finish_reason": finish, "tokens_out": tokens_out, **usage}

    # ---- async API (called from FastAPI handlers) ------------------------
    async def load(self, adapter_path: str | None = None, adapter: str | None = None) -> None:
        loop = asyncio.get_running_loop()
        await self._submit(lambda: self._load_sync(adapter, adapter_path), loop)

    async def unload(self) -> None:
        loop = asyncio.get_running_loop()
        await self._submit(self._unload_sync, loop)

    async def generate(self, messages: list[dict], *, max_tokens: int, temperature: float, top_p: float,
                       cancel: threading.Event) -> tuple[asyncio.Queue, asyncio.Future]:
        """Start generation. Returns (token_queue, done_future). Queue gets str tokens then None sentinel."""
        loop = asyncio.get_running_loop()
        token_q: asyncio.Queue = asyncio.Queue()

        def emit(text: str) -> None:
            loop.call_soon_threadsafe(token_q.put_nowait, text)

        def run() -> dict[str, Any]:
            try:
                return self._generate_sync(messages, max_tokens, temperature, top_p, cancel, emit)
            finally:
                loop.call_soon_threadsafe(token_q.put_nowait, None)

        # Always run the job, even if cancel is already set: run() is what queues the end-of-stream
        # sentinel. Skipping it would leave the caller's stream waiting forever.
        done = self._submit(run, loop)
        return token_q, done

    def count_tokens(self, text: str) -> int:
        """Token count with the loaded model's tokenizer; the character estimate when no model is loaded."""
        tok = self._tok
        if tok is None:
            from localrag.rag.chunker import estimate_tokens

            return estimate_tokens(text)
        return len(tok.encode(text))

    def shutdown(self) -> None:
        self._q.put(_STOP)
        self._thread.join(timeout=10)


class FakeEngine:
    """Deterministic stand-in for tests. Echoes a canned answer built from the prompt's last line."""

    def __init__(self, model_id: str = "fake", reply: str | None = None, token_delay: float = 0.0):
        self.model_id = model_id
        self.token_delay = token_delay
        self.emitted = 0
        self.state = ModelState(state="ready", model_id=model_id)
        self.reply = reply
        self.calls: list[str] = []

    async def load(self, adapter_path: str | None = None, adapter: str | None = None) -> None:
        self.state.state = "ready"
        self.state.adapter = adapter

    async def unload(self) -> None:
        self.state.state = "unloaded"

    async def generate(self, messages: list[dict], *, max_tokens: int, temperature: float, top_p: float,
                       cancel: threading.Event) -> tuple[asyncio.Queue, asyncio.Future]:
        loop = asyncio.get_running_loop()
        self.calls.append(messages)
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        text = self.reply or "Fake answer. " + last_user.strip().splitlines()[-1][:80]
        token_q: asyncio.Queue = asyncio.Queue()
        done: asyncio.Future = loop.create_future()

        async def pump() -> None:
            n = 0
            for word in text.split(" "):
                if cancel.is_set():
                    break
                await token_q.put(word + " ")
                n += 1
                self.emitted += 1
                await asyncio.sleep(self.token_delay)
            await token_q.put(None)
            from localrag.rag.chunker import estimate_tokens

            prompt_chars = sum(len(m["content"]) for m in messages)
            done.set_result({"finish_reason": "cancelled" if cancel.is_set() else "stop", "tokens_out": n,
                             "tokens_in": estimate_tokens("x" * prompt_chars), "prompt_tps": None,
                             "gen_tps": None, "peak_mem_gb": 0.0})

        asyncio.create_task(pump())
        return token_q, done

    def shutdown(self) -> None:
        return None
