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
        "Hi, I'm HR-D2. I'm a practice interview robot, not a real recruiter, so relax. Nothing "
        "you say here is shared, and you can delete your session afterwards. I'll ask you a few "
        "questions, and you'll get my feedback at the end. Let's get started.",
    ),
    "prepare_resume": ("Give me a moment to look over your résumé.",),
    "nudge": (
        "Take your time. Whenever you're ready.",
        "No rush. Start whenever you're ready.",
    ),
    "move_on": ("That's okay. Let's try a different one.",),
    "repeat": ("Sure.", "Of course."),
    "pause": ("Let's take a short break.",),
    "resume": ("Okay, let's pick up where we left off.",),
    "candidate_ack": (
        "I can't speak for a real team on that one, but it's a good thing to ask a real "
        "interviewer.",
    ),
    "closing": (
        "Alright, that's the end of the interview. Thanks for doing this with me. Give me a "
        "moment to put my notes together.",
    ),
    "report_ready": ("Your feedback is ready on your phone.",),
    "end_early": ("Sure, let's stop there.", "Of course. Let's wrap up here."),
}

_BY_TONE: dict[str, dict[str, tuple[str, ...]]] = {
    "warm": {
        "quick_ack": ("Okay.", "Alright.", "Right.", "Mm-hm.", "I see."),
        "ack": ("Okay, thanks.", "Alright, thank you.", "Okay, got it."),
        "transition": (
            "Alright, let's move on.",
            "Okay, different topic.",
            "Let's switch gears a little.",
            "Alright, next one.",
        ),
    },
    "neutral": {
        "quick_ack": ("Okay.", "Right.", "I see.", "Alright."),
        "ack": ("Okay, thank you.", "Got it.", "Alright."),
        "transition": ("Let's move on.", "Okay, next one.", "Different topic now."),
    },
    "formal": {
        "quick_ack": ("I see.", "Alright.", "Okay.", "Understood."),
        "ack": ("Thank you.", "Understood, thank you.", "Alright, thank you."),
        "transition": (
            "Let's move on.",
            "Now, a different topic.",
            "Next, a different kind of question.",
        ),
    },
}

FOLLOWUPS: dict[AnswerLabel, tuple[str, ...]] = {
    AnswerLabel.TOO_SHORT: (
        "Can you tell me a bit more about that?",
        "Could you go into a little more detail?",
    ),
    AnswerLabel.NO_EXAMPLE: (
        "Can you think of a specific time that happened?",
        "Do you have a real example of that from your own experience?",
    ),
    AnswerLabel.ACTION_VAGUE: (
        "What did you do yourself, specifically?",
        "What was your own part in that?",
    ),
    AnswerLabel.RESULT_MISSING: (
        "And how did it turn out?",
        "So what happened in the end?",
    ),
}

CANDIDATE_PROMPT = "Before we wrap up, do you have any questions for me?"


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

    def intro(self, name: str) -> Line:
        line = self.pick("intro")
        first = name.split()[0] if name.strip() else ""
        if not first:
            return line
        return Line(f"{line.id}.named", line.text.replace("Hi,", f"Hi {first},", 1))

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


def warm_lines() -> list[Line]:
    order = ("quick_ack", "transition", "ack", "repeat", "nudge")
    return [line for category in order for line in all_lines() if line.id.split(".")[0] == category]
