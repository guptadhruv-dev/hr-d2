from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ibot.analytics.report import Report
from ibot.config import InterviewSettings
from ibot.models import Answer, AnswerLabel, CandidateProfile, Plan, Question, Transcript


class Message:
    __slots__ = ()


class Event(Message):
    __slots__ = ()


class Command(Message):
    __slots__ = ()


class Phase(StrEnum):
    IDLE = "idle"
    PREPARING = "preparing"
    GREETING = "greeting"
    ASKING = "asking"
    LISTENING = "listening"
    ACKNOWLEDGING = "acknowledging"
    PAUSED = "paused"
    CLOSING = "closing"
    DONE = "done"


class OperatorAction(StrEnum):
    REPEAT = "repeat"
    SKIP = "skip"
    PAUSE = "pause"
    RESUME = "resume"
    END = "end"
    RESET = "reset"


@dataclass(frozen=True, slots=True)
class SessionRequested(Event):
    session_id: str
    settings: InterviewSettings
    profile: CandidateProfile


@dataclass(frozen=True, slots=True)
class PlanReady(Event):
    session_id: str
    plan: Plan


@dataclass(frozen=True, slots=True)
class SpeechStarted(Event):
    utterance_id: str
    continues: bool = False


@dataclass(frozen=True, slots=True)
class SpeechFinished(Event):
    utterance_id: str


@dataclass(frozen=True, slots=True)
class UserSpeechStarted(Event):
    pass


@dataclass(frozen=True, slots=True)
class PersonSeen(Event):
    x: float
    y: float
    size: float


@dataclass(frozen=True, slots=True)
class HeadTurned(Event):
    x: float


@dataclass(frozen=True, slots=True)
class UserTurnEnded(Event):
    answer: Answer


@dataclass(frozen=True, slots=True)
class NoResponse(Event):
    pass


@dataclass(frozen=True, slots=True)
class FollowUpDecided(Event):
    request_id: int
    label: AnswerLabel | None
    text: str | None = None
    line_id: str | None = None
    reaction: str | None = None
    relisten: bool = False
    mood: str | None = None
    end: bool = False
    switch: bool = False
    focus: str = ""
    focus_kind: str = ""
    next_question: str = ""


@dataclass(frozen=True, slots=True)
class ReportReady(Event):
    session_id: str
    report: Report


@dataclass(frozen=True, slots=True)
class OperatorCommand(Event):
    action: OperatorAction


@dataclass(frozen=True, slots=True)
class PhaseChanged(Event):
    old: Phase
    new: Phase


@dataclass(frozen=True, slots=True)
class Say(Command):
    utterance_id: str
    text: str
    line_id: str | None = None


@dataclass(frozen=True, slots=True)
class StopSpeaking(Command):
    pass


@dataclass(frozen=True, slots=True)
class Listen(Command):
    question_id: str
    session_id: str = ""
    settings: InterviewSettings | None = None


@dataclass(frozen=True, slots=True)
class AnswerCaptureChanged(Event):
    session_id: str
    turn_id: int
    active: bool
    audio_source: str
    auto_continue: bool
    limit_reached: bool = False


@dataclass(frozen=True, slots=True)
class StopListening(Command):
    pass


@dataclass(frozen=True, slots=True)
class SetExpression(Command):
    name: str


@dataclass(frozen=True, slots=True)
class ShowMood(Command):
    name: str


@dataclass(frozen=True, slots=True)
class Gesture(Command):
    name: str


@dataclass(frozen=True, slots=True)
class PreparePlan(Command):
    session_id: str
    settings: InterviewSettings
    profile: CandidateProfile


@dataclass(frozen=True, slots=True)
class DecideFollowUp(Command):
    request_id: int
    question: Question
    prompt: str
    answer: Answer
    allow_followup: bool
    settings: InterviewSettings
    history: tuple[tuple[str, str], ...] = ()
    name: str = ""
    recent_lines: tuple[str, ...] = ()
    ack: str = ""
    focus: str = ""
    focus_kind: str = ""
    allow_switch: bool = False


@dataclass(frozen=True, slots=True)
class BuildReport(Command):
    transcript: Transcript
