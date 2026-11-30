"""Deterministic check: does a chat message need live information from the web?

The app is local-first, so this check is deliberately conservative. It only looks at the message text.
Nothing here sends anything: a positive result only means the server will ask the user for permission.

Rules
- A message triggers web lookup when it contains one of the LIVE_TERMS as a whole word or phrase
  (case-insensitive): weather, forecast, temperature, rain, news, latest, today, current, price, stock,
  exchange rate, score, who won, breaking (plus simple inflections listed in the pattern).
- A message never triggers when it refers to the user's own material (DOC_REFERENCES), for example
  "my files", "the document", "according to", "the attached". This check wins over any live term.
- A message is a weather question when it mentions weather, rain or snow, or when it mentions forecast or
  temperature together with a time word (today, tomorrow, tonight, this week, weekend, now, outside).
  A weather question needs a place. A place is found only from:
    1. "in / at / for / near / around" followed by a word that is not a time word or a pronoun
       ("weather in Paris", "rain for New York tomorrow"), or
    2. a capitalised word right before "weather" or "forecast" ("Paris weather").
  If no place is found the server asks the user which city, and searches nothing.

Limits
- Keyword matching has false positives ("the current version of our policy", "the sales forecast"). These cost
  a permission dialog, never a silent request: nothing is sent without permission.
- It has false negatives too (a live question phrased without any of the terms). The per-message
  "Search the web" control covers those.
- Place detection is lexical. It does not know which words are real places, and it misses forms such as
  "what's it like outside in my town" (no place: the user is asked) or lower-case "paris weather".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LIVE_TERMS = (
    "weather", "forecast", "temperature", "rain", "news", "latest", "today", "current", "price", "stock",
    "exchange rate", "score", "who won", "breaking",
)
_LIVE = re.compile(
    r"\b(weather|forecasts?|temperatures?|rain(?:ing|y|s)?|news|latest|today|current(?:ly)?|prices?|"
    r"stocks?|exchange\s+rates?|scores?|who\s+won|breaking)\b",
    re.IGNORECASE,
)

DOC_REFERENCES = (
    "my files", "my file", "my documents", "my document", "my docs", "my notes", "my sources", "my data",
    "the sources", "the source", "these sources", "the documents", "the document", "this document",
    "in the document", "in the file", "the file", "this file", "the attached", "attached file", "the attachment",
    "according to", "the pdf", "this pdf", "the spreadsheet", "the report", "the uploaded", "indexed",
    "in my folder", "the folder",
)
_DOC_REF = re.compile(r"\b(?:" + "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in DOC_REFERENCES) + r")\b",
                      re.IGNORECASE)

_WEATHER_WORD = re.compile(r"\b(weather|rain(?:ing|y|s)?|snow(?:ing|y|s)?)\b", re.IGNORECASE)
_WEATHER_MAYBE = re.compile(r"\b(forecasts?|temperatures?)\b", re.IGNORECASE)
_TIME = re.compile(r"\b(today|tomorrow|tonight|this\s+week|weekend|now|outside)\b", re.IGNORECASE)
_TIME_HINT = re.compile(r"\b(today|tomorrow|tonight|this\s+week(?:end)?|weekend)\b", re.IGNORECASE)

# Words that can follow "in/at/for" but are not places.
_NOT_PLACE = frozenset("""
today tomorrow tonight now the a an this that next last my our your his her their its here there it me us
morning afternoon evening night weekend week month year general celsius fahrenheit degrees advance case
order fact total time detail details summary short brief english french german spanish
monday tuesday wednesday thursday friday saturday sunday
january february march april may june july august september october november december
""".split())
_PLACE_AFTER = re.compile(
    # Later words of a place must be capitalised ("New York City"); the first may be lower case ("paris").
    r"\b(?:in|at|for|near|around)\s+((?:the\s+)?[^\W\d_][\w.'\-]*(?:[ \t]+(?-i:[A-Z])[\w.'\-]*){0,3})",
    re.IGNORECASE,
)
_PLACE_BEFORE = re.compile(r"\b([A-Z][\w.'\-]+(?:[ \t]+[A-Z][\w.'\-]+){0,2})[ \t]+(?:weather|forecast)\b")
_NOT_PLACE_BEFORE = frozenset({"what", "whats", "what's", "how", "hows", "how's", "is", "the", "any", "current",
                               "latest", "today", "todays", "today's", "tomorrow", "tomorrows", "tomorrow's",
                               "weekend", "local", "my", "our", "your", "weather", "will", "does", "show", "get",
                               "tell", "give", "check", "find", "search"})

MAX_PLACE_CHARS = 60
MAX_PLACE_WORDS = 5


@dataclass(frozen=True)
class Intent:
    reason: str            # the matched term, shown to the user in the permission dialog
    weather: bool = False
    place: str | None = None
    time_hint: str = ""    # today | tomorrow | tonight | this week | weekend, kept in weather queries


def refers_to_own_material(message: str) -> bool:
    return bool(_DOC_REF.search(message))


def find_place(message: str) -> str | None:
    for m in _PLACE_AFTER.finditer(message):
        words = m.group(1).split()
        first = words[0].lower().strip(".,'")
        if first == "the":
            # "the Hague", "the Bay Area" count; "the morning", "the document" do not.
            if len(words) < 2 or not words[1][:1].isupper():
                continue
        elif first in _NOT_PLACE:
            continue
        # Stop at the first time word or non-place word after the place ("Paris tomorrow" -> "Paris").
        kept = [words[0]]
        for w in words[1:]:
            if w.lower().strip(".,?!'") in _NOT_PLACE:
                break
            kept.append(w)
        return " ".join(kept).strip(" .,?!")
    for m in _PLACE_BEFORE.finditer(message):
        words = m.group(1).split()
        while words and words[0].lower().rstrip("?,.") in _NOT_PLACE_BEFORE:
            words = words[1:]
        if words and words[-1].lower() not in _NOT_PLACE and words[-1].lower() not in _NOT_PLACE_BEFORE:
            return " ".join(words)
    return None


def time_hint(message: str) -> str:
    m = _TIME_HINT.search(message)
    return re.sub(r"\s+", " ", m.group(1).lower()) if m else ""


def is_weather(message: str) -> bool:
    if _WEATHER_WORD.search(message):
        return True
    return bool(_WEATHER_MAYBE.search(message) and _TIME.search(message))


def detect(message: str) -> Intent | None:
    """The live-information intent of a message, or None when it should be answered from local sources only."""
    if refers_to_own_material(message):
        return None
    m = _LIVE.search(message) or _WEATHER_WORD.search(message)
    if not m:
        return None
    reason = re.sub(r"\s+", " ", m.group(1).lower())
    if is_weather(message):
        return Intent(reason=reason, weather=True, place=find_place(message), time_hint=time_hint(message))
    return Intent(reason=reason)


def weather_intent(message: str) -> Intent | None:
    """Weather intent for a message the user explicitly sent to the web (force), ignoring the document check."""
    if not is_weather(message):
        return None
    return Intent(reason="weather", weather=True, place=find_place(message), time_hint=time_hint(message))


def as_place_reply(message: str) -> str | None:
    """The message as a city name, when it answers the 'which city?' question. Short, no question, no live
    or document wording. Returns None for anything that looks like a new question."""
    text = message.strip().strip(".!").strip()
    text = re.sub(r"^(?:in|at|for|near)\s+", "", text, flags=re.IGNORECASE)
    if not text or len(text) > MAX_PLACE_CHARS or "?" in text or "\n" in text:
        return None
    if len(text.split()) > MAX_PLACE_WORDS or refers_to_own_material(text) or _LIVE.search(text):
        return None
    if not re.fullmatch(r"[^\W\d_][\w .,'\-]*", text):
        return None
    return text
