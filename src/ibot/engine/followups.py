from __future__ import annotations

import re

from ibot.models import AnswerLabel

_WORD = re.compile(r"[a-z']+")
_FIRST_PERSON = {"i", "i'm", "i've", "i'd", "me", "my", "myself", "we", "our", "us"}
_RESULT_MARKERS = re.compile(
    r"\b(result|results|outcome|in the end|ended up|turned out|learn(ed|t)|lesson|"
    r"improv\w*|increas\w*|reduc\w*|sav(ed|ing)|achiev\w*|succeed\w*|success\w*|"
    r"finally|eventually|launched|shipped|delivered|won|grade|percent|%|\d+)\b"
)


def judge_answer(text: str, *, too_short_words: int) -> AnswerLabel:
    words = _WORD.findall(text.lower())
    if len(words) < too_short_words:
        return AnswerLabel.TOO_SHORT
    if not _FIRST_PERSON.intersection(words):
        return AnswerLabel.NO_EXAMPLE
    i_count = sum(w in {"i", "i'm", "i've", "i'd", "me", "my", "myself"} for w in words)
    we_count = sum(w in {"we", "our", "us"} for w in words)
    if we_count >= 4 and i_count * 3 < we_count:
        return AnswerLabel.ACTION_VAGUE
    if not _RESULT_MARKERS.search(text.lower()):
        return AnswerLabel.RESULT_MISSING
    return AnswerLabel.GOOD


_REPEAT_REQUEST = re.compile(
    r"\b(repeat|say that again|say it again|come again|pardon|didn't (catch|hear)|"
    r"what was the question|one more time|sorry\?)"
)


def is_repeat_request(text: str) -> bool:
    lowered = text.lower().strip()
    return len(lowered.split()) <= 12 and bool(_REPEAT_REQUEST.search(lowered))


_END_REQUEST = re.compile(
    r"\b(?:(?:end|stop|finish|quit|wrap up)\s+(?:the|this|our)\s+(?:interview|session|practice)"
    r"|(?:i|we)(?:\s+want|\s+wanna|\s+would\s+like|'d\s+like)\s+to\s+(?:stop|end|finish|quit)\b"
    r"|let'?s\s+(?:stop|end|finish|wrap\s+(?:it\s+)?up)\b"
    r"|that'?s\s+(?:enough|all)\s+for\s+(?:today|now)"
    r"|i\s+(?:have|need|got)\s+to\s+go\b)"
)
_NEGATION = re.compile(r"\b(?:don'?t|do not|not|never|no)\b")


def wants_to_end(text: str) -> bool:
    lowered = text.lower().replace("\u2019", "'").strip()
    if len(lowered.split()) > 15:
        return False
    match = _END_REQUEST.search(lowered)
    return bool(match) and not _NEGATION.search(lowered[: match.start()])
