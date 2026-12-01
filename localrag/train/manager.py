"""Training job manager. One job at a time, in a background thread that drives a worker subprocess.

Flow: select feedback -> build JSONL (real tokenizer) -> write lora.yaml -> run worker (own process group)
-> stream progress -> gate on validation loss -> record adapter ready/rejected/failed.
Chat is paused (423) while a job runs; indexing and training share the same heavy-job rule.
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from localrag import db
from localrag.config import ROOT, Settings
from localrag.train import dataset, recipe
from localrag.util import now_iso

log = logging.getLogger("localrag.train")
MIN_RELATIVE_IMPROVEMENT = 0.03   # best validation loss must be at least 3% below the base model's
MIN_HOLDOUT_GAIN = 0.05           # adapter must recall at least 5 points more held-out content than base
WEAK_BASE_RECALL = 0.5            # held-out items below this base recall are the only ones scored
CANCEL_GRACE_S = 10


def next_version(conn) -> str:
    rows = conn.execute("SELECT version FROM adapters").fetchall()
    nums = [int(r["version"][1:]) for r in rows if r["version"][1:].isdigit()]
    return f"v{(max(nums) if nums else 0) + 1:03d}"


def adapters_dir(settings: Settings) -> Path:
    return settings.data_dir / "adapters"


class TrainManager:
    def __init__(self, settings: Settings, heavy: threading.Lock):
        self.settings = settings
        self.heavy = heavy
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self.state: dict[str, Any] = {"state": "idle"}
        self._tokenizer = None
        self._tokenizer_model: str | None = None
        self._before_hook: Callable[[], bool] | None = None
        self._after_hook: Callable[[bool], None] | None = None

    def set_engine_hooks(self, before: Callable[[], bool] | None, after: Callable[[bool], None] | None) -> None:
        """before() runs first in a job and returns True when it released the chat model; after(unloaded) runs
        last, before the heavy-job slot is released, so the model can be loaded again."""
        self._before_hook = before
        self._after_hook = after

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def tokenizer(self):
        # Keyed by model id: after a model switch the old tokenizer would mis-measure example lengths.
        model_id = self.settings.model.id
        if self._tokenizer is None or self._tokenizer_model != model_id:
            self._tokenizer = _load_tokenizer(model_id)
            self._tokenizer_model = model_id
        return self._tokenizer

    def preview(self) -> dict[str, Any]:
        conn = db.connect(self.settings.db_path)
        note = None
        try:
            tok = self.tokenizer()
        except Exception as exc:  # noqa: BLE001 - preview still works without length filtering
            tok, note = None, f"length filter unavailable: {type(exc).__name__}"
        plan = dataset.select(conn, self.settings, tokenizer=tok)
        return {"counts": plan.counts, "ready": plan.ready, "reasons": plan.reasons, "note": note}

    def start(self, job_id_hint: int | None = None) -> tuple[int, str]:
        """Start a job. Raises ValueError with a reason when the data is insufficient."""
        conn = db.connect(self.settings.db_path)
        plan = dataset.select(conn, self.settings, tokenizer=self.tokenizer())
        if not plan.ready:
            raise ValueError("; ".join(plan.reasons))
        if not self.heavy.acquire(blocking=False):
            raise RuntimeError("another heavy job is running")
        try:
            return self._start_locked(plan)
        except BaseException:
            self.heavy.release()
            raise

    def _start_locked(self, plan) -> tuple[int, str]:
        conn = db.connect(self.settings.db_path)
        with self._lock:
            if self.running:
                raise RuntimeError("training already running")
            version = next_version(conn)
            cur = conn.execute(
                "INSERT INTO jobs(kind, status, params_json, created_at, started_at) "
                "VALUES ('train', 'running', ?, ?, ?)", (f'{{"version": "{version}"}}', now_iso(), now_iso()))
            job_id = cur.lastrowid
            adir = adapters_dir(self.settings) / version
            conn.execute(
                "INSERT INTO adapters(version, base_model, path, status, job_id, created_at) "
                "VALUES (?, ?, ?, 'training', ?, ?)",
                (version, self.settings.model.id, str(adir), job_id, now_iso()))
            self._cancel.clear()
            self.state = {"state": "preparing", "job_id": job_id, "version": version, "iter": 0,
                          "total_iters": None, "train_loss": None, "val_loss": None, "base_val_loss": None,
                          "started_at": now_iso()}
            self._thread = threading.Thread(target=self._run, args=(job_id, version, adir),
                                            name=f"train-{version}", daemon=True)
            self._thread.start()
            return job_id, version

    def cancel(self) -> bool:
        if not self.running:
            return False
        self._cancel.set()
        proc = self._proc
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        return True

    def shutdown(self) -> None:
        if self.running:
            self.cancel()
            if self._thread:
                self._thread.join(timeout=CANCEL_GRACE_S + 5)
            proc = self._proc
            if proc and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    # ---- background thread ----------------------------------------------
    def _run(self, job_id: int, version: str, adir: Path) -> None:
        conn = db.connect(self.settings.db_path)
        status, error = "failed", None
        unloaded = False
        try:
            if self._before_hook is not None:
                try:
                    unloaded = bool(self._before_hook())
                except Exception:  # a failed unload must not stop training; the model stays loaded
                    log.exception("could not release the chat model before training %s", version)
            adir.mkdir(parents=True, exist_ok=True)
            tokenizer = self.tokenizer()
            plan = dataset.select(conn, self.settings, tokenizer=tokenizer)
            self._update_state(state="preparing_anchors")
            anchors = self._self_anchors(plan, adir)
            if self._cancel.is_set():  # cancelled during anchors: do not start training
                status = "cancelled"
                return
            counts = dataset.build(conn, self.settings, plan, adir, tokenizer=tokenizer, self_anchors=anchors)
            if counts["n_train"] < 2 or counts["n_valid"] < self.settings.feedback.min_valid_examples:
                raise ValueError(f"not enough examples after length filtering: {counts}")
            cfg = recipe.lora_config(self.settings, adir, adir, counts["n_train"])
            recipe.write_config(cfg, adir / "lora.yaml")
            self._update_state(state="training", total_iters=cfg["iters"], **{"n_train": counts["n_train"]})
            rc = self._run_worker(adir / "lora.yaml", adir / "train.log")
            if self._cancel.is_set():
                status = "cancelled"
            elif rc != 0 or not (adir / "adapters.safetensors").exists():
                raise RuntimeError(f"training process exited with code {rc}; see train.log")
            else:
                self._update_state(state="evaluating")
                status, metrics = self._gate(adir)
                if status == "ready":
                    probe = self._probe(adir)
                    metrics["quality"] = probe
                    if not probe["passed"]:
                        status = "rejected"
                        metrics["gate"] = "quality probe failed (empty or repetitive answers)"
                if status == "ready":
                    held = self._holdout(adir, plan.holdout)
                    metrics["holdout"] = held
                    if held.get("signal") == "scored":
                        if held["recall_adapter"] < held["recall_base"] + MIN_HOLDOUT_GAIN:
                            status = "rejected"
                            metrics["gate"] = (f"held-out recall on items base got wrong did not improve: "
                                               f"{held['recall_base']:.2f} -> {held['recall_adapter']:.2f}")
                        else:
                            metrics["gate"] = (f"passed loss, quality and held-out check: recall "
                                               f"{held['recall_base']:.2f} -> {held['recall_adapter']:.2f}")
                    elif held.get("signal") == "none":
                        metrics["gate"] = "passed loss and quality checks (no held-out item where base was wrong)"
                    elif held.get("signal") == "probe_failed":
                        status = "rejected"
                        metrics["gate"] = "held-out check could not run (the probe returned no answers; see the server log)"
                if self._cancel.is_set():  # cancelled during evaluation: the result is not recorded as ready
                    status = "cancelled"
                    return
                self._finish_row(conn, version, status, counts, cfg, metrics, None)
                conn.execute("UPDATE jobs SET status='succeeded', finished_at=? WHERE id=?", (now_iso(), job_id))
                self._update_state(state="done", gate=metrics.get("gate"))
                return
        except Exception as exc:  # recorded on the adapter and job rows
            log.exception("training %s failed", version)
            status, error = ("cancelled" if self._cancel.is_set() else "failed"), f"{type(exc).__name__}: {exc}"[:500]
        finally:
            try:
                from localrag import usage

                st = self.state
                try:
                    usage.record(conn, kind="train", ref=version, model_id=self.settings.model.id, adapter=version,
                                 tokens_in=st.get("trained_tokens") or 0, tokens_out=0,
                                 duration_ms=_elapsed_ms(st.get("started_at")),
                                 gen_tps=st.get("tokens_per_second"), peak_mem_gb=st.get("peak_memory_gb"),
                                 status=status)
                except Exception:  # noqa: BLE001 - usage is best effort; it must not block the rows or the slot
                    log.exception("could not record training usage for %s", version)
                if status != "ready" and status != "rejected":
                    self._finish_row(conn, version, status, {}, {}, {}, error)
                    conn.execute("UPDATE jobs SET status=?, error=?, finished_at=? WHERE id=?",
                                 ("cancelled" if status == "cancelled" else "failed", error, now_iso(), job_id))
                    self._update_state(state="cancelled" if status == "cancelled" else "failed", error=error)
            finally:
                try:
                    if self._after_hook is not None:
                        self._after_hook(unloaded)
                except Exception:  # a failed reload is logged; the slot must still be released
                    log.exception("could not reload the chat model after training %s", version)
                self.heavy.release()

    def _run_worker(self, cfg_path: Path, log_path: Path) -> int:
        if self._cancel.is_set():   # cancelled while the dataset was built: never start the worker
            return -1
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        with log_path.open("w", encoding="utf-8") as logf:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "localrag.train.worker", str(cfg_path)],
                cwd=str(ROOT), env=env, start_new_session=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            if self._cancel.is_set():  # cancel() ran between the check above and self._proc being set
                _kill_group(self._proc, signal.SIGTERM)
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                logf.write(line)
                logf.flush()
                if line.startswith("LRAG "):
                    self._on_event(line[5:].strip())
            return self._proc.wait()

    def _on_event(self, raw: str) -> None:
        import json

        try:
            ev = json.loads(raw)
        except ValueError:
            return
        if not isinstance(ev, dict):  # a bare JSON value is not a progress event; ignore it
            return
        if ev.get("event") == "train":
            self._update_state(iter=ev.get("iteration"), train_loss=ev.get("train_loss"),
                               peak_memory_gb=ev.get("peak_memory"), tokens_per_second=ev.get("tokens_per_second"),
                               trained_tokens=ev.get("trained_tokens"))
        elif ev.get("event") == "val":
            it, loss = ev.get("iteration"), ev.get("val_loss")
            updates: dict[str, Any] = {"val_loss": loss, "iter": it}
            if it == 0:
                updates["base_val_loss"] = loss
            with self._lock:
                self.state.setdefault("val_history", []).append({"iter": it, "val_loss": loss})
            self._update_state(**updates)

    def _run_probe(self, spec: Path, timeout: int) -> tuple[int, str]:
        """Run a probe subprocess in its own process group; return (returncode, stdout). Tracked in self._proc,
        so cancel() stops it the same way it stops the training worker."""
        if self._cancel.is_set():  # cancelled between probes: do not start the next one
            return 1, ""
        proc = subprocess.Popen([sys.executable, "-m", "localrag.train.probe", str(spec)], cwd=str(ROOT),
                                env=dict(os.environ, PYTHONUNBUFFERED="1"), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, start_new_session=True)
        self._proc = proc
        if self._cancel.is_set():  # cancel() ran between the check above and self._proc being set
            _kill_group(proc, signal.SIGTERM)
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc, signal.SIGKILL)
            out, err = proc.communicate()
        finally:
            self._proc = None
        if proc.returncode != 0:
            # Without this a crashed probe only shows up as "quality probe failed" with no reason.
            log.warning("probe %s exited %s: %s", spec.name, proc.returncode, (err or "")[-500:])
        return proc.returncode, out or ""

    def _record_usage(self, kind: str, ref: str, counts: dict[str, Any]) -> None:
        """Token usage of a model call made by training (probe or self-anchor generation)."""
        from localrag import usage

        conn = db.connect(self.settings.db_path)
        usage.record(conn, kind=kind, ref=ref, model_id=self.settings.model.id, adapter=None,
                     tokens_in=counts.get("tokens_in", 0), tokens_out=counts.get("tokens_out", 0),
                     status="done" if counts else "failed")

    def _update_state(self, **kw: Any) -> None:
        with self._lock:
            self.state.update(kw)

    def _gate(self, adir: Path) -> tuple[str, dict[str, Any]]:
        """Loss check only: the adapter must have trainable weights and its best validation loss after the
        base measurement (iteration 0) must beat the base loss by MIN_RELATIVE_IMPROVEMENT. This does not
        judge answer quality; the UI labels it as a loss check."""
        hist = self.state.get("val_history", [])
        base = next((h["val_loss"] for h in hist if h["iter"] == 0), None)
        after = [h["val_loss"] for h in hist if h["iter"] not in (None, 0)]
        final = hist[-1]["val_loss"] if hist else None
        best = min(after) if after else None
        best_iter = min(((h["val_loss"], h["iter"]) for h in hist if h["iter"] not in (None, 0)), default=(None, None))[1]
        metrics = {"base_val_loss": base, "final_val_loss": final, "best_val_loss": best, "best_iter": best_iter,
                   "val_history": hist,
                   "trainable_tensors": _tensor_count(adir / "adapters.safetensors")}
        if base is None or best is None:
            metrics["gate"] = "no validation data"
            return "rejected", metrics
        if metrics["trainable_tensors"] == 0:
            metrics["gate"] = "adapter has no trainable weights"
            return "rejected", metrics
        improved = best <= base * (1 - MIN_RELATIVE_IMPROVEMENT)
        metrics["gate"] = "passed loss check" if improved else (
            f"best validation loss not {MIN_RELATIVE_IMPROVEMENT:.0%} below base")
        return ("ready" if improved else "rejected"), metrics

    def _self_anchors(self, plan, adir: Path) -> list[dict[str, Any]]:
        """Base-model answers to up to 8 of the user's own prompts. Training on them keeps the base behaviour
        on questions the user did not correct. Answers that fail the quality check are not used."""
        import json as _json

        from localrag.train import quality

        rows = (plan.style + plan.thumbs_up)[:8]
        if not rows:
            return []
        spec = adir / "self_anchors.json"
        spec.write_text(_json.dumps({"model": self.settings.model.id, "adapter_path": None,
                                     "prompts": [r["prompt"] for r in rows], "max_tokens": 160}), encoding="utf-8")
        _, stdout = self._run_probe(spec, timeout=1200)
        answers, counts = [], {}
        for line in stdout.splitlines():
            if line.startswith("PROBE "):
                counts = _json.loads(line[6:])
                answers = counts["answers"]
        self._record_usage("anchor", f"anchor:{adir.name}", counts)
        out = []
        for row, answer in zip(rows, answers):
            if quality.check([answer])["passed"]:
                out.append({"id": row["id"], "chat_id": row["chat_id"] or f"fb-{row['id']}",
                            "prompt": row["prompt"], "answer": answer.strip()})
        (adir / "self_anchors.json").write_text(_json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out

    def _generate_for(self, adir: Path, label: str, prompts: list, adapter_path: str | None) -> tuple[list[str], dict]:
        import json as _json

        spec = adir / f"{label}.json"
        spec.write_text(_json.dumps({"model": self.settings.model.id, "adapter_path": adapter_path,
                                     "prompts": prompts, "max_tokens": 160}), encoding="utf-8")
        _, stdout = self._run_probe(spec, timeout=900)
        answers, counts = [], {}
        for line in stdout.splitlines():
            if line.startswith("PROBE "):
                counts = _json.loads(line[6:])
                answers = counts["answers"]
        self._record_usage("probe", f"{label}:{adir.name}", counts)
        return answers, counts

    def _holdout(self, adir: Path, holdout: list[dict[str, Any]]) -> dict[str, Any]:
        """Held-out corrections were never trained on. Score base and adapter answers by how much of each
        correction's content the answer recovers. Recall is a rough signal, not a quality judgement."""
        from localrag.feedback import content_words

        if not holdout:
            return {"n": 0}

        def item_recall(ans: str, correction: str) -> float:
            tgt = set(content_words(correction))
            return len(tgt & set(content_words(ans))) / len(tgt) if tgt else 0.0

        # Only items the base model gets wrong can show an improvement. Items it already answers well
        # (recall >= WEAK_BASE_RECALL) say nothing about the adapter, so they are not scored.
        base_answers, _ = self._generate_for(adir, "holdout_base", [h["prompt"] for h in holdout], None)
        if len(base_answers) < len(holdout):
            return {"n": len(holdout), "scored": 0, "signal": "probe_failed"}
        base_scores = [item_recall(a, h["correction"]) for a, h in zip(base_answers, holdout)]
        weak = [h for h, s in zip(holdout, base_scores) if s < WEAK_BASE_RECALL]
        if not weak:
            return {"n": len(holdout), "scored": 0, "signal": "none",
                    "recall_base": round(sum(base_scores) / len(base_scores), 3)}
        adapter_answers, _ = self._generate_for(adir, "holdout_adapter", [h["prompt"] for h in weak], str(adir))
        if len(adapter_answers) < len(weak):
            return {"n": len(holdout), "scored": 0, "signal": "probe_failed"}
        adapter_scores = [item_recall(a, h["correction"]) for a, h in zip(adapter_answers, weak)]
        weak_base = [item_recall(a, h["correction"]) for a, h in zip(base_answers, holdout)
                     if item_recall(a, h["correction"]) < WEAK_BASE_RECALL]
        return {"n": len(holdout), "scored": len(weak), "signal": "scored",
                "recall_base": round(sum(weak_base) / len(weak_base), 3),
                "recall_adapter": round(sum(adapter_scores) / len(adapter_scores), 3)}

    def _probe(self, adir: Path) -> dict[str, Any]:
        """Greedy answers from the adapter on up to 4 validation prompts, checked by train/quality.py."""
        import json as _json

        from localrag.train import quality

        prompts = []
        for line in (adir / "valid.jsonl").read_text(encoding="utf-8").splitlines()[:4]:
            msgs = _json.loads(line)["messages"]
            prompts.append(msgs[:-1])  # drop the reference answer
        spec = adir / "probe.json"
        spec.write_text(_json.dumps({"model": self.settings.model.id, "adapter_path": str(adir),
                                     "prompts": prompts, "max_tokens": 128}), encoding="utf-8")
        rc, stdout = self._run_probe(spec, timeout=900)
        answers, counts = [], {}
        for line in stdout.splitlines():
            if line.startswith("PROBE "):
                out = _json.loads(line[6:])
                answers, counts = out["answers"], out
        self._record_usage("probe", f"probe:{adir.name}", counts)
        result = quality.check(answers)
        result["returncode"] = rc
        if rc != 0:
            result["passed"] = False
        return result

    def _finish_row(self, conn, version, status, counts, cfg, metrics, error) -> None:
        import json

        conn.execute(
            "UPDATE adapters SET status=?, n_train=?, n_valid=?, n_anchor=?, dataset_sha=?, hyperparams_json=?, "
            "metrics_json=?, error=?, finished_at=? WHERE version=?",
            (status, counts.get("n_train"), counts.get("n_valid"), counts.get("n_anchor"),
             _dataset_sha(adapters_dir(self.settings) / version), json.dumps(cfg.get("hyperparams", {})),
             json.dumps(metrics, default=float), error, now_iso(), version))


def _kill_group(proc: subprocess.Popen, sig: int) -> None:
    """Signal a child's process group; a group that already exited is not an error."""
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def _elapsed_ms(started_at: str | None) -> int | None:
    from datetime import datetime, timezone

    if not started_at:
        return None
    start = datetime.fromisoformat(started_at)
    return int((datetime.now(timezone.utc) - start).total_seconds() * 1000)


def _dataset_sha(adir: Path) -> str | None:
    import hashlib

    h = hashlib.sha256()
    for name in ("train.jsonl", "valid.jsonl"):
        p = adir / name
        if not p.exists():
            return None
        h.update(p.read_bytes())
    return h.hexdigest()


def _tensor_count(path: Path) -> int:
    try:
        import mlx.core as mx

        return len(mx.load(str(path)))
    except Exception:  # noqa: BLE001 - an unreadable adapter has no usable weights
        return 0


def _load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)
