"""Feedback: grounding score and classification for corrections.

A correction is 'style' when its content words mostly appear in the sources the model saw (training on it
teaches phrasing and grounding behaviour). Otherwise it is 'knowledge': new facts the sources lack. Knowledge
corrections are indexed as documents for retrieval and never trained on, so the adapter does not learn facts.
"""
from __future__ import annotations

import re

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its itself just me more most my no nor not now of off on once only or other our
ours out over own same she should so some such than that the their theirs them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you
your yours also may might must shall yes
""".split())


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2 and w not in STOPWORDS]


MIN_CORRECTION_WORDS = 5
_SOURCES = re.compile(r"^SOURCES:\n(?P<block>.*)\n\nQUESTION: (?P<q>.*)$", re.DOTALL)


def split_prompt(messages: list[dict]) -> tuple[str, str]:
    """(sources block, question) of the last user message of a RAG prompt."""
    user = source_text_from_prompt(messages)
    m = _SOURCES.match(user)
    if not m:
        return "", user
    return m.group("block"), m.group("q")


def question_from_prompt(prompt_json: str) -> str:
    import json

    return split_prompt(json.loads(prompt_json))[1]


def grounding_score(correction: str, source_text: str, question: str = "") -> float | None:
    """Share of the correction's content words (question words removed) found in the sources block.

    Returns None when fewer than MIN_CORRECTION_WORDS distinct content words remain, so a short or
    question-echoing correction is never trained on as if it were grounded.
    """
    words = set(content_words(correction)) - set(content_words(question))
    if len(words) < MIN_CORRECTION_WORDS:
        return None
    source_words = set(content_words(source_text))
    return round(len(words & source_words) / len(words), 4)


def classify(score: float | None, threshold: float) -> str:
    if score is None:
        return "unknown"
    return "style" if score >= threshold else "knowledge"


def source_text_from_prompt(messages: list[dict]) -> str:
    """The user message of a RAG prompt holds the SOURCES block; that is what the model was grounded on."""
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""
