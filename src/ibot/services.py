from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Coroutine
from dataclasses import replace
from typing import Any, Protocol

from ibot.analytics.report import Report, build_report
from ibot.bus import Bus
from ibot.config import FollowUpConfig, MetricsConfig
from ibot.engine.followups import judge_answer, wants_to_end
from ibot.engine.lines import Lines
from ibot.engine.machine import InterviewEngine
from ibot.engine.planner import build_plan
from ibot.engine.questions import QuestionBank
from ibot.messages import (
    BuildReport,
    DecideFollowUp,
    Event,
    FollowUpDecided,
    PhaseChanged,
    PlanReady,
    PreparePlan,
    ReportReady,
)
from ibot.models import AnswerLabel
from ibot.store import SessionStore

log = logging.getLogger(__name__)


class _TaskOwner:
    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[None]] = set()

    def _spawn(self, coro: Coroutine[Any, Any, None], name: str) -> None:
        task = asyncio.get_running_loop().create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


class EngineService:
    def __init__(self, bus: Bus, engine: InterviewEngine) -> None:
        self._bus = bus
        self._engine = engine
        bus.subscribe(Event, self._on_event, name="engine")

    def _on_event(self, event: Event) -> None:
        for msg in self._engine.handle(event):
            if isinstance(msg, PhaseChanged):
                log.info("phase %s → %s", msg.old, msg.new)
            self._bus.publish(msg)


class PlannerService:
    def __init__(
        self, bus: Bus, bank: QuestionBank, rng: random.Random, tailor: Any = None
    ) -> None:
        self._bus = bus
        self._bank = bank
        self._rng = rng
        self._tailor = tailor
        bus.subscribe(PreparePlan, self._on_prepare, name="planner")

    async def _on_prepare(self, cmd: PreparePlan) -> None:
        tailored: tuple[str, ...] = ()
        if self._tailor is not None:
            try:
                tailored = await self._tailor.questions(cmd.settings, cmd.profile)
            except Exception:
                log.exception("tailoring failed; using the question bank")
        plan = build_plan(self._bank, cmd.settings, self._rng, tailored)
        log.info("plan: %s", ", ".join(q.id for q in plan.questions))
        self._bus.publish(PlanReady(cmd.session_id, plan))


class FollowUpPolicy(Protocol):
    async def decide(self, req: DecideFollowUp) -> FollowUpDecided: ...


class RuleBasedFollowUps:
    def __init__(self, cfg: FollowUpConfig, rng: random.Random) -> None:
        self._cfg = cfg
        self._rng = rng

    async def decide(self, req: DecideFollowUp) -> FollowUpDecided:
        if wants_to_end(req.answer.text):
            return FollowUpDecided(req.request_id, None, end=True)
        label = judge_answer(req.answer.text, too_short_words=self._cfg.too_short_words)
        if not req.allow_followup or label is AnswerLabel.GOOD or not req.question.scored:
            return FollowUpDecided(req.request_id, label)
        line = Lines(req.settings.tone, self._rng).followup(label)
        return FollowUpDecided(req.request_id, label, line.text, line.id)


class FollowUpService(_TaskOwner):
    def __init__(self, bus: Bus, policy: FollowUpPolicy, cfg: FollowUpConfig) -> None:
        super().__init__()
        self._bus = bus
        self._policy = policy
        self._timeout = cfg.timeout_s
        self._reasoning_timeout = cfg.reasoning_timeout_s
        bus.subscribe(DecideFollowUp, self._on_decide, name="followups")

    def _on_decide(self, req: DecideFollowUp) -> None:
        self._spawn(self._decide(req), f"followup-{req.request_id}")

    async def _decide(self, req: DecideFollowUp) -> None:
        limit = self._reasoning_timeout if req.settings.reasoning else self._timeout
        try:
            result = await asyncio.wait_for(self._policy.decide(req), limit)
            if result.request_id != req.request_id:
                raise ValueError(
                    f"policy answered request {result.request_id}, not {req.request_id}"
                )
            if not req.allow_followup and result.text:
                result = replace(result, text=None, line_id=None)
        except TimeoutError:
            log.warning("follow-up decision timed out after %.1fs; moving on", limit)
            result = FollowUpDecided(req.request_id, None)
        except Exception:
            log.exception("follow-up policy failed; moving on")
            result = FollowUpDecided(req.request_id, None)
        self._bus.publish(result)


class ReportService:
    def __init__(
        self, bus: Bus, cfg: MetricsConfig, store: SessionStore | None, writer: Any = None
    ) -> None:
        self._bus = bus
        self._cfg = cfg
        self._store = store
        self._writer = writer
        bus.subscribe(BuildReport, self._on_build, name="report")

    async def _on_build(self, cmd: BuildReport) -> None:
        t = cmd.transcript
        coaching: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
        if self._writer is not None:
            try:
                coaching = await self._writer.feedback(t)
            except Exception:
                log.exception("coaching feedback failed; numbers-only report")
        try:
            report = build_report(t, self._cfg)
            report = replace(
                report, coaching_strengths=coaching[0], coaching_improvements=coaching[1]
            )
        except Exception:
            log.exception("report building failed; sending a minimal report")
            report = _minimal_report(t.session_id)
        if self._store is not None:
            try:
                path = await asyncio.to_thread(self._store.save, t, report)
                log.info("session saved to %s", path)
            except Exception:
                log.exception("could not save session %s", t.session_id)
        self._bus.publish(ReportReady(t.session_id, report))


def _minimal_report(session_id: str) -> Report:
    return Report(
        session_id=session_id,
        questions_asked=0,
        questions_answered=0,
        avg_answer_s=None,
        avg_thinking_s=None,
        avg_wpm=None,
        fillers_per_min=None,
        top_filler=None,
        headline="Thanks for practising. Your detailed feedback isn't available this time.",
        strengths=(),
        improvements=(),
        turns=(),
    )
