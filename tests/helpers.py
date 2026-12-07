from __future__ import annotations

import random

from ibot.config import Config, InterviewSettings, load_config, settings_with
from ibot.engine.machine import InterviewEngine
from ibot.engine.planner import build_plan
from ibot.engine.questions import QuestionBank
from ibot.messages import (
    Event,
    FollowUpDecided,
    Message,
    PlanReady,
    PreparePlan,
    Say,
    SessionRequested,
    SpeechFinished,
)
from ibot.models import AnswerLabel, CandidateProfile

CONFIG: Config = load_config()
BANK = QuestionBank.load(CONFIG.paths.questions_dir)

GOOD_ANSWER = (
    "During my internship I noticed our deploy script failed often, which slowed the whole "
    "team down. I read the logs, found a race condition, and rewrote the script myself. In "
    "the end failures dropped by eighty percent and the team adopted my version."
)


def settings(**changes: object) -> InterviewSettings:
    return settings_with(CONFIG.interview, changes)


class EngineDriver:
    def __init__(self, seed: int = 0) -> None:
        self.engine = InterviewEngine(random.Random(seed))
        self.out: list[Message] = []

    def send(self, event: Event) -> list[Message]:
        msgs = self.engine.handle(event)
        self.out += msgs
        return msgs

    def start(self, **changes: object) -> None:
        s = settings(**changes)
        msgs = self.send(SessionRequested("s1", s, CandidateProfile()))
        prep = next(m for m in msgs if isinstance(m, PreparePlan))
        plan = build_plan(BANK, prep.settings, random.Random(0))
        self.send(PlanReady("s1", plan))

    def last(self, kind: type) -> Message:
        return next(m for m in reversed(self.out) if isinstance(m, kind))

    def finish_speech(self) -> list[Message]:
        say = self.last(Say)
        assert isinstance(say, Say)
        return self.send(SpeechFinished(say.utterance_id))

    def said(self) -> list[str]:
        return [m.text for m in self.out if isinstance(m, Say)]

    def decide(
        self, request_id: int, text: str | None = None, reaction: str | None = None
    ) -> list[Message]:
        label = AnswerLabel.GOOD if text is None else AnswerLabel.RESULT_MISSING
        return self.send(FollowUpDecided(request_id, label, text, reaction=reaction))
