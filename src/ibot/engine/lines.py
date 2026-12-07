from __future__ import annotations

import random
from dataclasses import dataclass

from ibot.config import Tone
from ibot.models import AnswerLabel


@dataclass(frozen=True, slots=True)
class Line:
    id: str
    text: str


_COMMON: dict[str, tuple[str, ...]] = {
    "intro": (
        "Hi, I'm HR-D2. I'm a practice interview robot, not a real recruiter. Nothing you say "
        "is graded or shared, and you can delete your session afterwards. I'll ask you a few "
        "questions, and at the end I'll give you direct feedback. Let's begin.",
    ),
    "prepare_resume": ("Give me a moment to read your résumé.",),
    "nudge": (
        "Take your time. Whenever you're ready.",
        "No rush. Start whenever you're ready.",
    ),
    "move_on": ("That's all right. Let's move on.",),
    "repeat": ("Of course.", "Sure, here it is again."),
    "pause": ("Let's take a short pause.",),
    "resume": ("Let's pick up where we left off.",),
    "candidate_ack": (
        "That's a good question to ask. Since I'm a practice robot, save it for your real "
        "interviewer. Asking it shows genuine interest.",
    ),
    "closing": (
        "That's the end of the interview. Thank you. Give me a moment to put my notes together.",
    ),
    "report_ready": ("Your feedback is ready on your phone.",),
}

_BY_TONE: dict[str, dict[str, tuple[str, ...]]] = {
    "warm": {
        "ack": (
            "Thank you, that's helpful.",
            "Great, thanks for sharing that.",
            "Okay, thank you.",
        ),
        "transition": ("Next question.", "Let's move on.", "Here's another one."),
    },
    "neutral": {
        "ack": ("Thank you.", "Okay.", "Understood."),
        "transition": ("Next question.", "Moving on."),
    },
    "formal": {
        "ack": ("Thank you.", "Thank you for your answer.", "Understood, thank you."),
        "transition": ("Next question.", "Let us continue."),
    },
}

FOLLOWUPS: dict[AnswerLabel, tuple[str, ...]] = {
    AnswerLabel.TOO_SHORT: (
        "Could you walk me through that in a bit more detail?",
        "Can you tell me more about that?",
    ),
    AnswerLabel.NO_EXAMPLE: (
        "Can you give me a specific example from your own experience?",
        "Could you describe one particular time that happened?",
    ),
    AnswerLabel.ACTION_VAGUE: (
        "What did you personally do in that situation?",
        "What was your own role in that, specifically?",
    ),
    AnswerLabel.RESULT_MISSING: (
        "And what was the outcome?",
        "How did it turn out in the end?",
    ),
}

CANDIDATE_PROMPT = "Before we finish, do you have any questions for me?"


class Lines:
    def __init__(self, tone: Tone, rng: random.Random) -> None:
        self._tone = tone
        self._rng = rng
        self._last: dict[str, int] = {}

    def pick(self, category: str) -> Line:
        variants, key = self._variants(category)
        i = self._rng.randrange(len(variants))
        if len(variants) > 1 and i == self._last.get(category):
            i = (i + 1) % len(variants)
        self._last[category] = i
        return Line(id=f"{key}.{i}", text=variants[i])

    def followup(self, label: AnswerLabel) -> Line:
        variants = FOLLOWUPS[label]
        i = self._rng.randrange(len(variants))
        return Line(id=f"followup.{label}.{i}", text=variants[i])

    def _variants(self, category: str) -> tuple[tuple[str, ...], str]:
        if category in _COMMON:
            return _COMMON[category], category
        return _BY_TONE[self._tone][category], f"{category}.{self._tone}"


def all_lines() -> list[Line]:
    out = [Line(f"{c}.{i}", t) for c, vs in _COMMON.items() for i, t in enumerate(vs)]
    for tone, cats in _BY_TONE.items():
        out += [Line(f"{c}.{tone}.{i}", t) for c, vs in cats.items() for i, t in enumerate(vs)]
    out += [
        Line(f"followup.{lab}.{i}", t) for lab, vs in FOLLOWUPS.items() for i, t in enumerate(vs)
    ]
    out.append(Line("candidate_prompt", CANDIDATE_PROMPT))
    return out
