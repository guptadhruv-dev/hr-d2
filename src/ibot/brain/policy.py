from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import replace

from ibot.brain.client import Brain, BrainError, parse_json
from ibot.brain.prompts import (
    FOCUS_KINDS,
    FOLLOWUP_SCHEMA,
    LABEL_SCHEMA,
    LABELS,
    MOODS,
    NEXT_QUESTION_SCHEMA,
    REPORT_SCHEMA,
    TAILOR_SCHEMA,
    followup_messages,
    label_messages,
    next_question_messages,
    report_messages,
    tailor_messages,
)
from ibot.config import InterviewSettings
from ibot.engine.followups import wants_to_end
from ibot.engine.lines import Lines
from ibot.messages import DecideFollowUp, FollowUpDecided
from ibot.models import AnswerLabel, CandidateProfile, QuestionKind, Transcript

log = logging.getLogger(__name__)

_MAX_FOLLOWUP_WORDS = 45
_MAX_REACTION_WORDS = 120
_FOLLOWUP_TOKENS = 4096
_LOOP_WORDS = 10
_LOOP_REPEATS = 4
_SENTENCE_REPEATS = 3
_REPEATED_SENTENCE_WORDS = 6
_MAX_QUESTION_WORDS = 90
_MAX_FOCUS_WORDS = 12
_BACK_TO_PLAN = re.compile(
    r"^(?:the\s+)?(?:normal|regular|usual|standard|original|planned|default)\b.*\bquestions?$",
    re.IGNORECASE,
)
_NOT_SPOKEN = re.compile(r"[`{}\[\]<>=|\\#*_^~]")
_LEADING_ACK = re.compile(
    r"^(?:okay|ok|alright|all right|right|i see|got it|mm-?hm+|mhm|sure|understood)[.,!]+\s*",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_NOT_SPEECH = frozenset(MOODS) | frozenset(LABELS)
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
            req.ack,
            req.focus,
            req.focus_kind,
            req.allow_switch,
        )
        text = await client.complete(
            messages,
            max_tokens=_FOLLOWUP_TOKENS,
            timeout=self._limit(req),
            schema=FOLLOWUP_SCHEMA,
            reasoning=req.settings.reasoning,
        )
        try:
            data = parse_json(text)
        except BrainError:
            salvaged = salvage_followup(text)
            if salvaged is None:
                raise
            log.warning("the follow-up reply was cut off; speaking the sentences that arrived")
            data = salvaged
        label = AnswerLabel(data["label"])
        mood = str(data.get("mood", "")) if data.get("mood") in MOODS else None
        log.info("follow-up label=%s mood=%s", label.value, mood)
        raw = without_ack(clean_reaction(str(data.get("reaction", ""))), req.ack)
        action = str(data.get("action", "continue"))
        if action == "end":
            log.info("the candidate asked to end the interview")
            return FollowUpDecided(
                req.request_id,
                label,
                reaction=shorten(split_reaction(raw)[0]) or None,
                end=True,
                mood=mood,
            )
        if action == "switch" and req.allow_switch:
            focus = clean_focus(data.get("focus"))
            question = clean_ai_question(data.get("next_question"))
            if question or not focus:
                kind = str(data.get("focus_kind"))
                kind = kind if kind in FOCUS_KINDS else "technical"
                log.info("switching to %s (%s)", focus or "the planned questions", kind)
                return FollowUpDecided(
                    req.request_id,
                    label,
                    reaction=shorten(split_reaction(raw)[0]) or None,
                    switch=True,
                    focus=focus,
                    focus_kind=kind if focus else "",
                    next_question=question if focus else "",
                    mood=mood,
                )
            log.warning("switch to %r came without a usable question; ignored", focus)
            raw = ""
        upcoming = clean_ai_question(data.get("next_question")) if req.focus else ""
        result = self._continue(req, data, label, raw, mood)
        if req.focus and not upcoming and not result.text and not result.relisten:
            upcoming = await self._next_question(client, req, messages, data)
        return replace(result, next_question=upcoming) if upcoming else result

    async def _next_question(self, client, req: DecideFollowUp, messages, data) -> str:
        try:
            reply = await client.complete_json(
                next_question_messages(messages, json.dumps(data), req.focus, req.focus_kind),
                max_tokens=120,
                timeout=self._limit(req),
                schema=NEXT_QUESTION_SCHEMA,
            )
        except (BrainError, KeyError, ValueError, TypeError) as e:
            log.warning("no next %s question (%s); the plan's next question follows", req.focus, e)
            return ""
        return clean_ai_question(reply.get("next_question"))

    def _continue(self, req: DecideFollowUp, data, label, raw: str, mood) -> FollowUpDecided:
        if bool(data.get("relisten")) and raw:
            return FollowUpDecided(
                req.request_id, label, reaction=without_loops(raw), relisten=True, mood=mood
            )
        statement, asked = split_reaction(raw)
        reaction = shorten(statement) or None
        if not req.allow_followup:
            return FollowUpDecided(req.request_id, label, reaction=reaction, mood=mood)
        spoken = clean_followup(str(data.get("followup", ""))) or clean_followup(asked)
        if spoken:
            return FollowUpDecided(req.request_id, label, spoken, reaction=reaction, mood=mood)
        return replace(self._templated(req, label, reaction), mood=mood)

    async def _decide_with_label(self, client, req: DecideFollowUp) -> FollowUpDecided:
        if wants_to_end(req.answer.text):
            return FollowUpDecided(req.request_id, None, end=True)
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
        if (
            label is AnswerLabel.GOOD
            or req.question.kind is not QuestionKind.MAIN
            or not req.question.scored
        ):
            return FollowUpDecided(req.request_id, label, reaction=reaction)
        line = Lines(req.settings.tone, self._rng).followup(label)
        return FollowUpDecided(req.request_id, label, line.text, line.id, reaction=reaction)


def clean_ai_question(value: object) -> str:
    text = " ".join(str(value or "").split()).strip().strip('"').strip()
    end = text.find("?")
    if end < 0 or _NOT_SPOKEN.search(text[: end + 1]):
        return ""
    text = text[: end + 1]
    return text if len(text.split()) <= _MAX_QUESTION_WORDS else ""


def clean_focus(value: object) -> str:
    words = str(value or "").replace('"', "").split()[:_MAX_FOCUS_WORDS]
    focus = " ".join(words).strip(" .,!?;:")
    return "" if _BACK_TO_PLAN.match(focus) else focus


def clean_reaction(text: str) -> str:
    text = " ".join(text.replace("\n", " ").split()).strip().strip('"').strip()
    if not text or text.lower().strip(" .!") in _NOT_SPEECH:
        return ""
    return text


def without_loops(text: str) -> str:
    words = text.split()
    seen: dict[tuple[str, ...], list[int]] = {}
    for i in range(len(words) - _LOOP_WORDS + 1):
        key = tuple(w.lower().strip(".,!?;:") for w in words[i : i + _LOOP_WORDS])
        starts = seen.setdefault(key, [])
        if starts and i - starts[-1] < _LOOP_WORDS:
            continue
        starts.append(i)
        if len(starts) >= _LOOP_REPEATS:
            words = words[: starts[1]]
            break
    sentences = [s.strip() for s in _SENTENCE_END.split(" ".join(words)) if s.strip()]
    said: dict[str, list[int]] = {}
    for i, sentence in enumerate(sentences):
        key = re.sub(r"\W+", " ", sentence.lower()).strip()
        if len(key.split()) < _REPEATED_SENTENCE_WORDS:
            continue
        seen = said.setdefault(key, [])
        seen.append(i)
        if len(seen) >= _SENTENCE_REPEATS:
            sentences = sentences[: seen[1]]
            break
    out = " ".join(sentences)
    if out != text.strip():
        log.warning(
            "the reply started repeating itself; stopped it after %d words", len(out.split())
        )
        end = max(out.rfind(c) for c in ".!?")
        out = out[: end + 1] if end > 0 else out
    return out


_FIELD = r'"{name}"\s*:\s*'


def salvage_followup(text: str) -> dict[str, object] | None:
    match = re.search(_FIELD.format(name="reaction") + '"', text)
    if match is None:
        return None
    chars: list[str] = []
    escaped = False
    for c in text[match.end() :]:
        if escaped:
            chars.append(c)
            escaped = False
        elif c == "\\":
            chars.append(c)
            escaped = True
        elif c == '"':
            break
        else:
            chars.append(c)
    partial = "".join(chars)
    try:
        reaction = json.loads('"' + re.sub(r"\\(?:u[0-9a-fA-F]{0,3})?$", "", partial) + '"')
    except json.JSONDecodeError:
        reaction = partial.replace("\\n", " ").replace('\\"', '"')
    end = max(reaction.rfind(c) for c in ".!?")
    reaction = reaction[: end + 1].strip() if end > 0 else ""
    if not reaction:
        return None
    relisten = re.search(_FIELD.format(name="relisten") + "(true|false)", text)
    label = re.search(_FIELD.format(name="label") + '"(\\w+)"', text)
    return {
        "relisten": relisten is None or relisten.group(1) == "true",
        "label": label.group(1) if label and label.group(1) in LABELS else "too_short",
        "reaction": reaction,
        "followup": "",
        "mood": "neutral",
        "action": "continue",
        "focus": "",
        "focus_kind": "behavioural",
        "next_question": "",
    }


def without_ack(text: str, ack: str) -> str:
    if not ack or not text:
        return text
    rest = _LEADING_ACK.sub("", text, count=1).lstrip(" ,.")
    if not rest or rest.lower().strip(" .!") in _NOT_SPEECH:
        return ""
    return rest[0].upper() + rest[1:]


def shorten(text: str) -> str:
    kept: list[str] = []
    words = 0
    for sentence in _SENTENCE_END.split(text):
        n = len(sentence.split())
        if kept and words + n > _MAX_REACTION_WORDS:
            break
        kept.append(sentence.strip())
        words += n
    out = " ".join(s for s in kept if s)
    return out if len(out.split()) <= _MAX_REACTION_WORDS + 5 else ""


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
