from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from ibot.config import InterviewSettings


class QuestionKind(StrEnum):
    WARMUP = "warmup"
    MAIN = "main"
    CANDIDATE = "candidate"


class AnswerLabel(StrEnum):
    GOOD = "good"
    TOO_SHORT = "too_short"
    NO_EXAMPLE = "no_example"
    ACTION_VAGUE = "action_vague"
    RESULT_MISSING = "result_missing"


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    text: str
    focus: str
    kind: QuestionKind = QuestionKind.MAIN
    scored: bool = True


@dataclass(frozen=True, slots=True)
class CandidateProfile:
    name: str = ""
    resume_text: str = ""


@dataclass(frozen=True, slots=True)
class Plan:
    questions: tuple[Question, ...]

    @property
    def main_count(self) -> int:
        return sum(q.kind is QuestionKind.MAIN for q in self.questions)


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    thinking_s: float
    duration_s: float
    audio_id: str = ""


@dataclass(frozen=True, slots=True)
class Turn:
    question: Question
    prompt: str
    is_followup: bool
    answer: Answer | None
    label: AnswerLabel | None = None


@dataclass(frozen=True, slots=True)
class Transcript:
    session_id: str
    settings: InterviewSettings
    profile: CandidateProfile
    turns: tuple[Turn, ...] = field(default_factory=tuple)
