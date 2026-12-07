from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ibot.models import Answer

_WORD = re.compile(r"[A-Za-z0-9']+")
_MIN_DURATION_FOR_RATE_S = 3.0


@dataclass(frozen=True, slots=True)
class AnswerMetrics:
    duration_s: float
    thinking_s: float
    word_count: int
    wpm: float | None
    filler_count: int
    fillers: tuple[tuple[str, int], ...]

    @property
    def fillers_per_min(self) -> float | None:
        if self.duration_s < _MIN_DURATION_FOR_RATE_S:
            return None
        return self.filler_count / self.duration_s * 60


def answer_metrics(answer: Answer, filler_words: tuple[str, ...]) -> AnswerMetrics:
    text = answer.text.lower()
    words = len(_WORD.findall(text))
    counts = Counter({f: len(_filler_pattern(f).findall(text)) for f in filler_words})
    fillers = tuple((f, c) for f, c in counts.most_common() if c)
    rate_ok = answer.duration_s >= _MIN_DURATION_FOR_RATE_S
    return AnswerMetrics(
        duration_s=answer.duration_s,
        thinking_s=answer.thinking_s,
        word_count=words,
        wpm=words / answer.duration_s * 60 if rate_ok else None,
        filler_count=sum(counts.values()),
        fillers=fillers,
    )


def _filler_pattern(filler: str) -> re.Pattern[str]:
    parts = [re.escape(p) for p in filler.lower().split()]
    return re.compile(r"(?<![A-Za-z'])" + r"[\s,]+".join(parts) + r"(?![A-Za-z'])")
