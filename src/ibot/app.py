from __future__ import annotations

import random
import uuid
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from ibot.analytics.report import Report
from ibot.bus import Bus
from ibot.config import Config, settings_with
from ibot.engine.machine import InterviewEngine
from ibot.engine.questions import QuestionBank
from ibot.messages import Phase, PhaseChanged, ReportReady, SessionRequested
from ibot.models import CandidateProfile
from ibot.services import (
    EngineService,
    FollowUpPolicy,
    FollowUpService,
    PlannerService,
    ReportService,
    RuleBasedFollowUps,
)
from ibot.store import SessionStore


class Interviewer:
    def __init__(
        self,
        config: Config,
        *,
        bank: QuestionBank | None = None,
        policy: FollowUpPolicy | None = None,
        store: SessionStore | None = None,
        seed: int | None = None,
        tailor: Any = None,
        writer: Any = None,
    ) -> None:
        self.config = config
        self.bus = Bus()
        self._rng = random.Random(seed)
        self._bank = bank or QuestionBank.load(config.paths.questions_dir)
        self._policy = policy or RuleBasedFollowUps(config.followups, self._rng)
        self._store = store
        self._tailor = tailor
        self._writer = writer
        self.engine = InterviewEngine(self._rng, quick_ack=config.speech.quick_ack)
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        EngineService(self.bus, self.engine)
        PlannerService(self.bus, self._bank, self._rng, self._tailor)
        FollowUpService(self.bus, self._policy, self.config.followups)
        ReportService(self.bus, self.config.metrics, self._store, self._writer)
        self._started = True

    def request_session(
        self,
        *,
        settings: Mapping[str, Any] | None = None,
        profile: CandidateProfile | None = None,
    ) -> str:
        session_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        merged = settings_with(self.config.interview, settings or {})
        self.bus.publish(SessionRequested(session_id, merged, profile or CandidateProfile()))
        return session_id

    async def run_session(
        self,
        *,
        settings: Mapping[str, Any] | None = None,
        profile: CandidateProfile | None = None,
    ) -> Report | None:
        ended = self.bus.expect(PhaseChanged, lambda m: m.new in (Phase.DONE, Phase.IDLE))
        report = self.bus.expect(ReportReady)
        self.request_session(settings=settings, profile=profile)
        if (await ended).new is Phase.IDLE:
            report.cancel()
            return None
        return (await report).report

    async def stop(self) -> None:
        await self.bus.close()
