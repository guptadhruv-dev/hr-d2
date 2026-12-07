from __future__ import annotations

import logging
import random
import re
from dataclasses import replace

from ibot.brain.client import Brain, BrainError
from ibot.brain.prompts import (
    FOLLOWUP_SCHEMA,
    LABEL_SCHEMA,
    MOODS,
    REPORT_SCHEMA,
    TAILOR_SCHEMA,
    followup_messages,
    label_messages,
    report_messages,
    tailor_messages,
)
from ibot.config import InterviewSettings
from ibot.engine.lines import Lines
from ibot.messages import DecideFollowUp, FollowUpDecided
from ibot.models import AnswerLabel, CandidateProfile, QuestionKind, Transcript

log = logging.getLogger(__name__)

_MAX_FOLLOWUP_WORDS = 30
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_REQUEST = re.compile(
    r"^(?:so|now|okay|ok|well|but|still|again)?[,\s]*(?:please\s+)?"
    r"(?:(?:tell|give|walk|talk|take|show)\s+me|explain|describe|share|elaborate|clarify|"
    r"be (?:more )?specific|try again|let me hear|let's hear|i'?d (?:like|love) to hear|"
    r"i want to hear|i need (?:you|to hear|a|an|one|some|the|more)|can you|could you|would you)\b",
    re.IGNORECASE,
)
_SECOND_ASK = re.compile(
    r",?\s+(?:and|or|also)\s+(?:how|what|why|which|who|when|where|did|do|does|can|could|"
    r"would|were|was|is|are)\s+\w",
    re.IGNORECASE,
)


class LlmFollowUps:
    def __init__(
        self,
        brain: Brain,
        fallback,
        rng: random.Random,
        *,
        timeout_s: float,
        reasoning_timeout_s: float | None = None,
    ) -> None:
        self._brain = brain
        self._fallback = fallback
        self._rng = rng
        self._timeout = timeout_s
        self._reasoning_timeout = reasoning_timeout_s or timeout_s

    def _limit(self, req: DecideFollowUp) -> float:
        return self._reasoning_timeout if req.settings.reasoning else self._timeout

    async def decide(self, req: DecideFollowUp) -> FollowUpDecided:
        client = await self._brain.pick()
        if client is None:
            return await self._fallback.decide(req)
        try:
            if client.writes_speech:
                return await self._decide_with_words(client, req)
            return await self._decide_with_label(client, req)
        except (BrainError, KeyError, ValueError, TypeError) as e:
            log.warning("follow-up brain failed (%s); using rules", e)
            return await self._fallback.decide(req)

    async def _decide_with_words(self, client, req: DecideFollowUp) -> FollowUpDecided:
        messages = followup_messages(
            req.question.text,
            req.prompt,
            req.answer.text,
            req.settings.role,
            req.settings.tone,
            req.allow_followup,
            str(req.question.kind),
            req.history,
            req.name,
            req.recent_lines,
            req.settings.strictness,
        )
        data = await client.complete_json(
            messages,
            max_tokens=260,
            timeout=self._limit(req),
            schema=FOLLOWUP_SCHEMA,
            reasoning=req.settings.reasoning,
        )
        label = AnswerLabel(data["label"])
        mood = str(data.get("mood", "")) if data.get("mood") in MOODS else None
        log.info("follow-up label=%s mood=%s", label.value, mood)
        raw = clean_reaction(str(data.get("reaction", "")))
        if bool(data.get("relisten")) and raw:
            return FollowUpDecided(req.request_id, label, reaction=raw, relisten=True, mood=mood)
        statement, asked = split_reaction(raw)
        reaction = statement or None
        if not req.allow_followup:
            return FollowUpDecided(req.request_id, label, reaction=reaction, mood=mood)
        spoken = clean_followup(str(data.get("followup", ""))) or clean_followup(asked)
        if spoken:
            return FollowUpDecided(req.request_id, label, spoken, reaction=reaction, mood=mood)
        return replace(self._templated(req, label, reaction), mood=mood)

    async def _decide_with_label(self, client, req: DecideFollowUp) -> FollowUpDecided:
        data = await client.complete_json(
            label_messages(req.prompt, req.answer.text),
            max_tokens=16,
            timeout=self._limit(req),
            schema=LABEL_SCHEMA,
        )
        label = AnswerLabel(data["label"])
        if not req.allow_followup:
            return FollowUpDecided(req.request_id, label)
        return self._templated(req, label)

    def _templated(
        self, req: DecideFollowUp, label: AnswerLabel, reaction: str | None = None
    ) -> FollowUpDecided:
        if label is AnswerLabel.GOOD or req.question.kind is not QuestionKind.MAIN:
            return FollowUpDecided(req.request_id, label, reaction=reaction)
        line = Lines(req.settings.tone, self._rng).followup(label)
        return FollowUpDecided(req.request_id, label, line.text, line.id, reaction=reaction)


def clean_reaction(text: str) -> str:
    text = " ".join(text.replace("\n", " ").split()).strip().strip('"').strip()
    if not text or len(text.split()) > 50:
        return ""
    return text


def split_reaction(text: str) -> tuple[str, str]:
    sentences = [s for s in _SENTENCE_END.split(text) if s.strip()]
    asks = [s for s in sentences if s.rstrip().endswith("?") or _REQUEST.match(s.strip())]
    statements = [s for s in sentences if s not in asks]
    questions = [s for s in asks if s.rstrip().endswith("?")]
    return " ".join(statements).strip(), (questions[0].strip() if questions else "")


def clean_followup(text: str) -> str:
    text = " ".join(text.replace("\n", " ").split()).strip().strip('"').strip()
    if not text or "?" not in text:
        return ""
    text = text[: text.index("?") + 1]
    second = _SECOND_ASK.search(text)
    if second:
        text = text[: second.start()].rstrip(" ,") + "?"
    if len(text.split()) > _MAX_FOLLOWUP_WORDS:
        return ""
    return text


class LlmTailor:
    def __init__(self, brain: Brain, *, timeout_s: float) -> None:
        self._brain = brain
        self._timeout = timeout_s

    async def questions(
        self, settings: InterviewSettings, profile: CandidateProfile
    ) -> tuple[str, ...]:
        if not profile.resume_text.strip():
            return ()
        client = await self._brain.pick()
        if client is None or not client.writes_speech:
            return ()
        try:
            data = await client.complete_json(
                tailor_messages(profile.resume_text, settings.role, settings.question_count),
                max_tokens=700,
                timeout=self._timeout,
                schema=TAILOR_SCHEMA,
                reasoning=settings.reasoning,
            )
        except BrainError as e:
            log.warning("résumé tailoring failed (%s); using the question bank", e)
            return ()
        out = []
        for item in data.get("questions", []):
            q = clean_tailored(str(item))
            if q:
                out.append(q)
        return tuple(out)


def clean_tailored(text: str) -> str:
    q = " ".join(text.split()).strip().strip('"').strip()
    if not q or q[-1] not in "?.":
        return ""
    if not 4 <= len(q.split()) <= 40:
        return ""
    return q


class LlmReportWriter:
    def __init__(
        self,
        brain: Brain,
        *,
        timeout_s: float,
    ) -> None:
        self._brain = brain
        self._timeout = timeout_s

    async def feedback(self, transcript: Transcript) -> tuple[tuple[str, ...], tuple[str, ...]]:
        qa = [
            (t.prompt, t.answer.text)
            for t in transcript.turns
            if t.answer is not None and t.question.kind is QuestionKind.MAIN
        ]
        if not qa:
            return (), ()
        client = await self._brain.pick()
        if client is None or not client.writes_speech:
            return (), ()
        try:
            data = await client.complete_json(
                report_messages(transcript.settings.role, qa),
                max_tokens=900,
                timeout=self._timeout,
                schema=REPORT_SCHEMA,
                reasoning=transcript.settings.reasoning,
            )
        except BrainError as e:
            log.warning("report writing failed (%s); numbers-only report", e)
            return (), ()
        return _points(data.get("strengths")), _points(data.get("improvements"))


def _points(items: object) -> tuple[str, ...]:
    if not isinstance(items, list):
        return ()
    return tuple(" ".join(str(i).split()) for i in items if str(i).strip())[:3]
