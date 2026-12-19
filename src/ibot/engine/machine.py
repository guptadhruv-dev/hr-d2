from __future__ import annotations

import random
import re
from dataclasses import replace

from ibot.config import InterviewSettings
from ibot.engine.followups import is_repeat_request
from ibot.engine.lines import Line, Lines
from ibot.messages import (
    BuildReport,
    DecideFollowUp,
    Event,
    FollowUpDecided,
    Gesture,
    Listen,
    Message,
    NoResponse,
    OperatorAction,
    OperatorCommand,
    Phase,
    PhaseChanged,
    PlanReady,
    PreparePlan,
    ReportReady,
    Say,
    SessionRequested,
    SetExpression,
    ShowMood,
    SpeechFinished,
    StopListening,
    StopSpeaking,
    UserTurnEnded,
)
from ibot.models import Answer, CandidateProfile, Plan, Question, QuestionKind, Transcript, Turn

_ACTIVE = (Phase.GREETING, Phase.ASKING, Phase.LISTENING, Phase.ACKNOWLEDGING, Phase.PAUSED)


_HISTORY_TURNS = 60
_RECENT_LINES = 6
_MAX_RELISTENS = 5
_ACK_CHANCE = 0.7
_ACK_MIN_WORDS = 4
_BRIDGE_CHANCE = 0.5
_MAX_SWITCHES = 4
_REQUEST_WORDS = 25
_SENTENCES = re.compile(r"(?<=[.!?])\s+")


def _without_questions(text: str | None) -> str | None:
    if not text:
        return text
    kept = [s for s in _SENTENCES.split(text) if s.strip() and not s.rstrip().endswith("?")]
    return " ".join(kept) or None


class InterviewEngine:
    def __init__(self, rng: random.Random | None = None, *, quick_ack: bool = False) -> None:
        self._rng = rng or random.Random()
        self._quick_ack = quick_ack
        self._phase = Phase.IDLE
        self._utterances = 0
        self._requests = 0
        self._clear_session()

    @property
    def phase(self) -> Phase:
        return self._phase

    def transcript(self) -> Transcript | None:
        if self._session_id is None or self._settings is None:
            return None
        return Transcript(self._session_id, self._settings, self._profile, tuple(self._turns))

    def handle(self, event: Event) -> list[Message]:
        out: list[Message] = []
        match event:
            case SessionRequested():
                self._on_session_requested(event, out)
            case PlanReady() if (
                self._phase is Phase.PREPARING and event.session_id == self._session_id
            ):
                self._on_plan_ready(event.plan, out)
            case SpeechFinished() if self._awaiting and event.utterance_id == self._awaiting:
                self._awaiting = None
                self._on_speech_done(out)
            case UserTurnEnded() if self._phase is Phase.LISTENING:
                self._on_answer(event.answer, out)
            case NoResponse() if self._phase is Phase.LISTENING:
                self._on_no_response(out)
            case FollowUpDecided():
                self._on_followup_decided(event, out)
            case ReportReady() if (
                self._phase is Phase.CLOSING and event.session_id == self._session_id
            ):
                self._report_ready = True
                self._maybe_finish(out)
            case OperatorCommand():
                self._on_operator(event.action, out)
        return out

    def _clear_session(self) -> None:
        self._session_id: str | None = None
        self._settings: InterviewSettings | None = None
        self._profile = CandidateProfile()
        self._lines = Lines("warm", self._rng)
        self._plan = Plan(())
        self._turns: list[Turn] = []
        self._index = 0
        self._prompt = ""
        self._prompt_line: str | None = None
        self._is_followup = False
        self._followups_used = 0
        self._nudged = False
        self._awaiting: str | None = None
        self._pending_request: int | None = None
        self._label_targets: dict[int, int] = {}
        self._relistens = 0
        self._acked = ""
        self._spoken_reactions: list[str] = []
        self._focus = ""
        self._focus_kind = ""
        self._focus_next = ""
        self._switches = 0
        self._ai_questions = 0
        self._paused_from: Phase | None = None
        self._closing_spoken = False
        self._report_requested = False
        self._report_ready = False

    def _on_session_requested(self, ev: SessionRequested, out: list[Message]) -> None:
        if self._phase not in (Phase.IDLE, Phase.DONE):
            return
        self._clear_session()
        self._session_id = ev.session_id
        self._settings = ev.settings
        self._profile = ev.profile
        self._lines = Lines(ev.settings.tone, self._rng)
        self._enter(Phase.PREPARING, out)
        out.append(SetExpression("thinking"))
        if ev.profile.resume_text:
            self._say(out, self._lines.pick("prepare_resume"), wait=False)
        out.append(PreparePlan(ev.session_id, ev.settings, ev.profile))

    def _on_plan_ready(self, plan: Plan, out: list[Message]) -> None:
        self._plan = plan
        self._enter(Phase.GREETING, out)
        out += [SetExpression("happy"), Gesture("wave")]
        self._say(out, self._lines.intro(self._profile.name))

    def _on_speech_done(self, out: list[Message]) -> None:
        match self._phase:
            case Phase.GREETING:
                self._ask(0, out)
            case Phase.ASKING:
                self._enter(Phase.LISTENING, out)
                out += [
                    SetExpression("attentive"),
                    Listen(self._question.id, self._session_id or "", self._settings),
                ]
            case Phase.CLOSING:
                self._closing_spoken = True
                self._maybe_finish(out)

    @property
    def _question(self) -> Question:
        return self._plan.questions[self._index]

    def _ask(
        self, index: int, out: list[Message], preface: Line | None = None, *, bridge: bool = True
    ) -> None:
        self._pending_request = None
        if index >= len(self._plan.questions):
            if preface:
                self._say(out, preface, wait=False)
            self._close(out)
            return
        if self._focus and self._focus_next:
            self._replace(index, self._focus_next)
        self._index = index
        q = self._question
        self._prompt = q.text
        self._prompt_line = "candidate_prompt" if q.kind is QuestionKind.CANDIDATE else None
        self._is_followup = False
        self._followups_used = 0
        self._relistens = 0
        self._nudged = False
        bridged = None
        if bridge and index > 0 and q.kind is QuestionKind.MAIN:
            scripted = preface is not None and preface.id.startswith(("move_on", "resume"))
            if preface is None or (not scripted and self._rng.random() < _BRIDGE_CHANCE):
                bridged = self._lines.pick("transition")
        for line in (preface, bridged):
            if line:
                self._say(out, line, wait=False)
        out.append(Gesture("ask"))
        self._ask_prompt(out)

    def _replace(self, index: int, text: str) -> None:
        current = self._plan.questions[index]
        if current.kind is QuestionKind.CANDIDATE:
            return
        self._ai_questions += 1
        question = Question(
            id=f"ai{self._ai_questions}",
            text=text,
            focus=self._focus,
            kind=QuestionKind.MAIN,
            scored=self._focus_kind == "behavioural",
        )
        questions = self._plan.questions
        self._plan = replace(
            self._plan, questions=(*questions[:index], question, *questions[index + 1 :])
        )
        self._focus_next = ""

    def _ask_prompt(self, out: list[Message]) -> None:
        self._enter(Phase.ASKING, out)
        out.append(SetExpression("neutral"))
        self._say(out, Line(self._prompt_line or "", self._prompt))

    def _on_answer(self, answer: Answer, out: list[Message]) -> None:
        if is_repeat_request(answer.text):
            self._repeat(out)
            return
        q = self._question
        self._turns.append(Turn(q, self._prompt, self._is_followup, answer))
        self._nudged = False
        self._enter(Phase.ACKNOWLEDGING, out)
        assert self._settings is not None
        out += [Gesture("nod"), SetExpression("thinking")]
        self._acked = self._maybe_ack(answer, out)
        allow = (
            q.kind is QuestionKind.MAIN
            and self._followups_used < self._settings.followups_per_question
        )
        self._requests += 1
        self._label_targets[self._requests] = len(self._turns) - 1
        history = tuple(
            (t.prompt, t.answer.text if t.answer is not None else "")
            for t in self._turns[:-1][-_HISTORY_TURNS:]
        )
        out.append(
            DecideFollowUp(
                self._requests,
                q,
                self._prompt,
                answer,
                allow,
                self._settings,
                history=history,
                name=self._profile.name,
                recent_lines=tuple(self._spoken_reactions[-_RECENT_LINES:]),
                ack=self._acked,
                focus=self._focus,
                focus_kind=self._focus_kind,
                allow_switch=q.kind is not QuestionKind.CANDIDATE
                and self._switches < _MAX_SWITCHES,
            )
        )
        self._pending_request = self._requests

    def _maybe_ack(self, answer: Answer, out: list[Message]) -> str:
        text = answer.text.strip()
        if (
            not self._quick_ack
            or len(text.split()) < _ACK_MIN_WORDS
            or text.endswith("?")
            or self._rng.random() >= _ACK_CHANCE
        ):
            return ""
        line = self._lines.pick("quick_ack")
        self._say(out, line, wait=False)
        return line.text

    def _on_followup_decided(self, ev: FollowUpDecided, out: list[Message]) -> None:
        turn_index = self._label_targets.pop(ev.request_id, None)
        fresh = self._phase is Phase.ACKNOWLEDGING and ev.request_id == self._pending_request
        if not fresh:
            ev = replace(ev, end=False, switch=False)
        elif ev.switch and (
            self._switches >= _MAX_SWITCHES or self._question.kind is QuestionKind.CANDIDATE
        ):
            ev = replace(ev, switch=False, reaction=None)
        steer = ev.end or ev.switch
        if steer:
            ev = replace(ev, relisten=False)
        relisten = (
            ev.relisten
            and fresh
            and self._relistens < _MAX_RELISTENS
            and turn_index == len(self._turns) - 1
        )
        keep = relisten and self._question.kind is QuestionKind.CANDIDATE
        latest = turn_index is not None and turn_index == len(self._turns) - 1
        if (relisten and not keep) or (steer and latest and self._only_a_request(turn_index)):
            self._turns.pop()
        elif ev.relisten and not relisten:
            ev = replace(ev, relisten=False, reaction=_without_questions(ev.reaction))
        if (keep or not relisten) and turn_index is not None and turn_index < len(self._turns):
            turn = self._turns[turn_index]
            self._turns[turn_index] = replace(
                turn, label=ev.label if turn.question.scored else None
            )
        if fresh:
            self._pending_request = None
            self._advance(ev, out)
        elif self._phase is Phase.CLOSING:
            self._maybe_build_report(out)

    def _only_a_request(self, turn_index: int) -> bool:
        answer = self._turns[turn_index].answer
        return answer is None or len(answer.text.split()) <= _REQUEST_WORDS

    def _advance(self, followup: FollowUpDecided, out: list[Message]) -> None:
        if followup.mood:
            out.append(ShowMood(followup.mood))
        reaction = Line("", followup.reaction) if followup.reaction else None
        if reaction is not None:
            self._spoken_reactions.append(reaction.text)
        if followup.end:
            self._say(out, reaction or self._lines.pick("end_early"), wait=False)
            self._close(out)
            return
        if followup.switch:
            self._switches += 1
            self._focus = followup.focus
            self._focus_kind = followup.focus_kind if followup.focus else ""
            self._focus_next = followup.next_question if followup.focus else ""
            if followup.focus:
                self._ask(self._index, out, preface=reaction, bridge=False)
            else:
                self._ask(self._index + 1, out, preface=reaction)
            return
        if self._focus and followup.next_question:
            self._focus_next = followup.next_question
        if followup.relisten:
            self._relistens += 1
            self._nudged = False
            if reaction is None:
                self._repeat(out)
                return
            self._enter(Phase.ASKING, out)
            out.append(SetExpression("attentive"))
            self._say(out, reaction)
            return
        if followup.text:
            self._relistens = 0
            self._followups_used += 1
            self._prompt = followup.text
            self._prompt_line = followup.line_id
            self._is_followup = True
            self._nudged = False
            if reaction is not None:
                self._say(out, reaction, wait=False)
            self._ask_prompt(out)
        else:
            kind = self._question.kind
            if reaction is None and (kind is QuestionKind.CANDIDATE or not self._acked):
                reaction = self._lines.pick(
                    "candidate_ack" if kind is QuestionKind.CANDIDATE else "ack"
                )
            self._ask(self._index + 1, out, preface=reaction)

    def _on_no_response(self, out: list[Message]) -> None:
        if not self._nudged:
            self._nudged = True
            self._enter(Phase.ASKING, out)
            self._say(out, self._lines.pick("nudge"))
            return
        self._turns.append(Turn(self._question, self._prompt, self._is_followup, None))
        self._ask(self._index + 1, out, preface=self._lines.pick("move_on"))

    def _repeat(self, out: list[Message]) -> None:
        self._say(out, self._lines.pick("repeat"), wait=False)
        self._ask_prompt(out)

    def _on_operator(self, action: OperatorAction, out: list[Message]) -> None:
        phase = self._phase
        match action:
            case OperatorAction.REPEAT if phase in (Phase.ASKING, Phase.LISTENING):
                self._stop(out)
                self._repeat(out)
            case OperatorAction.SKIP if phase in (
                Phase.ASKING,
                Phase.LISTENING,
                Phase.ACKNOWLEDGING,
            ):
                self._stop(out)
                if phase is not Phase.ACKNOWLEDGING:
                    self._turns.append(Turn(self._question, self._prompt, self._is_followup, None))
                self._ask(self._index + 1, out)
            case OperatorAction.PAUSE if phase in (
                Phase.ASKING,
                Phase.LISTENING,
                Phase.ACKNOWLEDGING,
            ):
                self._stop(out)
                self._paused_from = phase
                self._pending_request = None
                self._say(out, self._lines.pick("pause"), wait=False)
                self._enter(Phase.PAUSED, out)
                out.append(SetExpression("neutral"))
            case OperatorAction.RESUME if phase is Phase.PAUSED:
                resume = self._lines.pick("resume")
                if self._paused_from is Phase.ACKNOWLEDGING:
                    self._ask(self._index + 1, out, preface=resume)
                else:
                    self._say(out, resume, wait=False)
                    self._ask_prompt(out)
                self._paused_from = None
            case OperatorAction.END if phase in _ACTIVE:
                self._stop(out)
                self._close(out)
            case OperatorAction.END if phase is Phase.CLOSING and not self._report_requested:
                self._label_targets.clear()
                self._maybe_build_report(out)
            case OperatorAction.RESET if phase is not Phase.IDLE:
                self._stop(out)
                self._clear_session()
                self._enter(Phase.IDLE, out)
                out.append(SetExpression("neutral"))

    def _stop(self, out: list[Message]) -> None:
        self._awaiting = None
        out += [StopSpeaking(), StopListening()]

    def _close(self, out: list[Message]) -> None:
        self._pending_request = None
        self._enter(Phase.CLOSING, out)
        out += [SetExpression("thinking"), Gesture("wave")]
        self._say(out, self._lines.pick("closing"))
        self._maybe_build_report(out)

    def _maybe_build_report(self, out: list[Message]) -> None:
        if self._report_requested or self._label_targets:
            return
        self._report_requested = True
        transcript = self.transcript()
        assert transcript is not None
        out.append(BuildReport(transcript))

    def _maybe_finish(self, out: list[Message]) -> None:
        if self._closing_spoken and self._report_ready:
            self._enter(Phase.DONE, out)
            out.append(SetExpression("happy"))
            self._say(out, self._lines.pick("report_ready"), wait=False)

    def _say(self, out: list[Message], line: Line, *, wait: bool = True) -> None:
        self._utterances += 1
        uid = f"u{self._utterances}"
        out.append(Say(uid, line.text, line.id or None))
        if wait:
            self._awaiting = uid

    def _enter(self, phase: Phase, out: list[Message]) -> None:
        if phase is not self._phase:
            out.append(PhaseChanged(self._phase, phase))
            self._phase = phase
