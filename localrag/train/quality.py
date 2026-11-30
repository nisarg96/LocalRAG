"""Pass/fail checks on probe answers. Deliberately simple: empty output and repetition loops are the failures
a small LoRA most often produces; they are cheap to detect and never acceptable."""
from __future__ import annotations

MAX_REPEAT_RATIO = 0.2   # share of repeated word 4-grams


def repeat_ratio(text: str) -> float:
    words = text.split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def check(answers: list[str]) -> dict:
    empty = sum(1 for a in answers if not a.strip())
    worst = max((repeat_ratio(a) for a in answers), default=0.0)
    passed = bool(answers) and empty == 0 and worst <= MAX_REPEAT_RATIO
    return {"passed": passed, "empty": empty, "max_repeat_ratio": round(worst, 3), "n": len(answers)}
