"""Dataset builder: approved feedback -> chat-format train/valid JSONL for mlx_lm lora.

Training examples:
- style corrections: target = the user's correction (grounded in the sources, teaches phrasing and grounding)
- thumbs-up answers: target = the model's own answer, capped at 1:1 with corrections
Excluded: thumbs-down without a correction, knowledge corrections (indexed as documents instead), excluded rows.
Anchors: refusal examples (same question, unrelated sources, target = "not found"), so the model still refuses
when the sources do not contain the answer.
Split is by chat, so validation never shares a conversation with training.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from localrag.config import Settings

REFUSAL = "I could not find this in the provided sources."
LENGTH_MARGIN = 16   # tokens kept free below max_seq_length for template tokens
_SOURCES_SPLIT = re.compile(r"^SOURCES:\n(?P<block>.*)\n\nQUESTION: (?P<q>.*)$", re.DOTALL)


HOLDOUT_EVERY = 5   # every 5th style correction (by id) is held out for the adapter-vs-base probe


@dataclass
class Plan:
    style: list[dict[str, Any]] = field(default_factory=list)
    thumbs_up: list[dict[str, Any]] = field(default_factory=list)
    holdout: list[dict[str, Any]] = field(default_factory=list)   # never trained on; scored by the probe
    counts: dict[str, int] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.reasons


def _question_key(messages: list[dict]) -> str:
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    m = _SOURCES_SPLIT.match(user)
    q = m.group("q") if m else user
    return re.sub(r"\W+", " ", q.lower()).strip()


def _rows(conn, sql: str) -> list[dict[str, Any]]:
    out = []
    for r in conn.execute(sql).fetchall():
        out.append({"id": r["id"], "chat_id": r["chat_id"], "rating": r["rating"],
                    "correction": r["correction"], "prompt": json.loads(r["prompt_json"]),
                    "answer": r["answer"]})
    return out


def select(conn, settings: Settings, tokenizer=None) -> Plan:
    """Pick the feedback that is eligible, drop examples that would not fit max_seq_length (when a tokenizer
    is given), and check the minimum-data rules on what remains."""
    fb = settings.feedback
    style = _rows(conn, "SELECT * FROM feedback WHERE correction IS NOT NULL AND kind='style' AND excluded=0 ORDER BY id")
    up_all = _rows(conn, "SELECT * FROM feedback WHERE correction IS NULL AND rating=1 AND excluded=0 ORDER BY id DESC")
    dropped = 0
    if tokenizer is not None:
        limit = _profile(settings).max_seq_length - LENGTH_MARGIN
        def fits(row, target):
            nonlocal dropped
            if _tokens(tokenizer, _assistant_example(row, target)) > limit:
                dropped += 1
                return False
            return True
        style = [r for r in style if fits(r, r["correction"])]
        up_all = [r for r in up_all if fits(r, r["answer"])]

    # Held-out corrections are removed from training, and their questions are excluded from thumbs-up too.
    holdout = [r for i, r in enumerate(style) if i % HOLDOUT_EVERY == HOLDOUT_EVERY - 1] if len(style) >= HOLDOUT_EVERY else []
    holdout_keys = {_question_key(r["prompt"]) for r in holdout}
    # A training row asking a held-out question would leak its answer into the held-out check: hold it out too.
    holdout += [r for r in style if r not in holdout and _question_key(r["prompt"]) in holdout_keys]
    holdout_ids = {r["id"] for r in holdout}
    style = [r for r in style if r["id"] not in holdout_ids]
    seen: set[str] = set()
    for row in holdout:
        seen.add(_question_key(row["prompt"]))
    for row in style:
        seen.add(_question_key(row["prompt"]))
    thumbs: list[dict[str, Any]] = []
    for row in up_all:
        key = _question_key(row["prompt"])
        if key in seen or len(thumbs) >= len(style) + len(holdout):   # 1:1 with all corrections
            continue
        seen.add(key)
        thumbs.append(row)

    plan = Plan(style=style, thumbs_up=thumbs, holdout=holdout)
    plan.counts = {"style_corrections": len(style) + len(holdout), "held_out": len(holdout),
                   "thumbs_up_used": len(thumbs),
                   "thumbs_up_available": len(up_all), "dropped_too_long": dropped}
    total_style = len(style) + len(holdout)
    if total_style < fb.min_style_corrections:
        plan.reasons.append(f"need at least {fb.min_style_corrections} style corrections (have {total_style})")
    if total_style + len(thumbs) < fb.min_user_examples:
        plan.reasons.append(f"need at least {fb.min_user_examples} examples (have {total_style + len(thumbs)})")
    return plan


def _assistant_example(row: dict[str, Any], target: str) -> dict[str, Any]:
    """System + final user turn + target. Earlier chat turns are dropped so the length stays predictable."""
    system = [m for m in row["prompt"] if m["role"] == "system"][:1]
    user = [m for m in row["prompt"] if m["role"] == "user"][-1:]
    return {"messages": [*system, *user, {"role": "assistant", "content": target}]}


def _refusal_example(row: dict[str, Any], other: dict[str, Any]) -> dict[str, Any] | None:
    """Same question, sources swapped for another chat's sources: the right behaviour is to refuse."""
    user = next((m["content"] for m in reversed(row["prompt"]) if m["role"] == "user"), "")
    m_row = _SOURCES_SPLIT.match(user)
    other_user = next((m["content"] for m in reversed(other["prompt"]) if m["role"] == "user"), "")
    m_other = _SOURCES_SPLIT.match(other_user)
    if not m_row or not m_other:
        return None
    swapped = f"SOURCES:\n{m_other.group('block')}\n\nQUESTION: {m_row.group('q')}"
    system = [m for m in row["prompt"] if m["role"] == "system"][:1]
    return {"messages": [*system, {"role": "user", "content": swapped}, {"role": "assistant", "content": REFUSAL}]}


def _chat_bucket(chat_id: str) -> float:
    return int(hashlib.sha1(chat_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def build(conn, settings: Settings, plan: Plan, out_dir: Path, tokenizer=None,
          self_anchors: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Write train.jsonl and valid.jsonl. Returns counts. Over-long examples are dropped and counted.
    self_anchors: base-model answers to some of the user's own prompts (see manager._self_anchors)."""
    tc = settings.training
    profile = _profile(settings)
    limit = profile.max_seq_length
    rng = random.Random(tc.seed)

    user_rows = [(row, _assistant_example(row, row["correction"])) for row in plan.style]
    user_rows += [(row, _assistant_example(row, row["answer"])) for row in plan.thumbs_up]

    dropped = 0
    kept: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row, ex in user_rows:
        if tokenizer is not None and _tokens(tokenizer, ex) > limit:
            dropped += 1
            continue
        kept.append((row, ex))
    if not kept:
        return {"n_train": 0, "n_valid": 0, "n_anchor": 0, "dropped_too_long": dropped}

    # Refusal anchors: about anchor_ratio_refusal of the final set.
    n_anchor = round(len(kept) * tc.anchor_ratio_refusal / (1 - tc.anchor_ratio_refusal))
    anchors: list[tuple[dict[str, Any], dict[str, Any]]] = []
    if n_anchor and len(kept) > 1:
        pool = [row for row, _ in kept]
        for i in range(n_anchor):
            row = pool[i % len(pool)]
            other = pool[(i + 1 + rng.randrange(len(pool) - 1)) % len(pool)] if len(pool) > 1 else row
            ex = _refusal_example(row, other)
            if ex is not None:
                anchors.append((row, ex))

    selfs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for item in self_anchors or []:
        row = {"chat_id": item["chat_id"], "id": item["id"]}
        ex = {"messages": [*item["prompt"], {"role": "assistant", "content": item["answer"]}]}
        if tokenizer is None or _tokens(tokenizer, ex) <= limit:
            selfs.append((row, ex))

    everything = kept + anchors + selfs
    chats = sorted({row["chat_id"] or f"fb-{row['id']}" for row, _ in everything}, key=_chat_bucket)
    valid_chats = set(chats[: max(1, round(len(chats) * 0.2))]) if len(chats) > 1 else set()

    train, valid = [], []
    for row, ex in everything:
        key = row["chat_id"] or f"fb-{row['id']}"
        # Self-anchors are base-model answers: they are easy to predict, so they stay out of validation
        # (otherwise they would lower the base loss and weaken the gate).
        if (row, ex) in selfs:
            train.append(ex)
        else:
            (valid if key in valid_chats else train).append(ex)
    if len(valid) < settings.feedback.min_valid_examples:
        # Not enough chats for validation: fall back to a small random hold-out.
        rng.shuffle(train)
        need = settings.feedback.min_valid_examples - len(valid)
        valid += train[:need]
        train = train[need:]

    # mlx_lm evaluates len(valid) // batch_size batches, so valid must hold whole batches (and >= batch_size).
    from localrag.train.recipe import batch_size_for

    batch = batch_size_for(profile)
    want = max(settings.feedback.min_valid_examples, batch)
    want = -(-want // batch) * batch
    while len(valid) < want and len(train) > 2:
        valid.append(train.pop())
    keep = len(valid) // batch * batch
    train += valid[keep:]
    valid = valid[:keep]

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("valid.jsonl", valid)):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for ex in rows:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return {"n_train": len(train), "n_valid": len(valid), "n_anchor": len(anchors), "n_self": len(selfs),
            "n_user": len(kept), "dropped_too_long": dropped,
            "feedback_ids": sorted({row["id"] for row, _ in kept})}


def _profile(settings: Settings):
    from localrag.train.recipe import profile_for

    return profile_for(settings)


def _tokens(tokenizer, example: dict[str, Any]) -> int:
    ids = tokenizer.apply_chat_template(example["messages"], tokenize=True, add_generation_prompt=False)
    # transformers 5 returns a BatchEncoding (a UserDict, not a dict); older versions return a list.
    if isinstance(ids, Mapping):
        ids = ids["input_ids"]
    return len(ids)
