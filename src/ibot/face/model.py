from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from ibot.analytics.report import Report
from ibot.bus import Bus
from ibot.messages import (
    Gesture,
    HeadTurned,
    Listen,
    PersonSeen,
    Phase,
    PhaseChanged,
    ReportReady,
    Say,
    SetExpression,
    ShowMood,
    SpeechFinished,
    SpeechStarted,
    StopListening,
    UserSpeechStarted,
    UserTurnEnded,
)

EXPRESSIONS = ("neutral", "happy", "thinking", "attentive")


@dataclass(frozen=True, slots=True)
class FaceState:
    phase: Phase = Phase.IDLE
    expression: str = "neutral"
    robot_caption: str = ""
    caption_at: float = -10.0
    speech_cps: float = 15.0
    caption_done: bool = False
    listening: bool = False
    user_talking: bool = False
    nod_at: float = -10.0
    cue: str = ""
    cue_at: float = -10.0
    mood: str = ""
    mood_at: float = -10.0
    report: Report | None = None
    session_id: str = ""
    mac_brain: bool = False
    person_x: float = 0.0
    person_y: float = 0.0
    person_at: float = -10.0
    head_x: float = 0.0
    links: tuple[tuple[str, str], ...] = field(default_factory=tuple)


class FaceModel:
    def __init__(
        self,
        bus: Bus,
        *,
        level: Callable[[], float] = lambda: 0.0,
        links: tuple[tuple[str, str], ...] = (),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self._state = FaceState(links=links)
        self._pending: dict[str, str] = {}
        self._speaking: tuple[str, int, float] | None = None
        self._clock = clock
        self.level = level
        bus.subscribe(SetExpression, self._on_expression, name="face-expression")
        bus.subscribe(Say, self._on_say, name="face-say")
        bus.subscribe(SpeechStarted, self._on_speech_started, name="face-speech-started")
        bus.subscribe(SpeechFinished, self._on_speech_finished, name="face-speech-finished")
        bus.subscribe(Listen, self._on_listen, name="face-listen")
        bus.subscribe(StopListening, self._on_stop_listening, name="face-stop-listening")
        bus.subscribe(UserTurnEnded, self._on_turn_ended, name="face-turn-ended")
        bus.subscribe(UserSpeechStarted, self._on_user_speech, name="face-user-speech")
        bus.subscribe(PhaseChanged, self._on_phase, name="face-phase")
        bus.subscribe(Gesture, self._on_gesture, name="face-gesture")
        bus.subscribe(ShowMood, self._on_mood, name="face-mood")
        bus.subscribe(ReportReady, self._on_report, name="face-report")
        bus.subscribe(PersonSeen, self._on_person, name="face-person")
        bus.subscribe(HeadTurned, self._on_head, name="face-head")

    def snapshot(self) -> FaceState:
        with self._lock:
            return self._state

    def set_mac_brain(self, connected: bool) -> None:
        self._update(mac_brain=connected)

    def set_session(self, session_id: str) -> None:
        self._update(session_id=session_id, report=None)

    def _update(self, **changes: object) -> None:
        with self._lock:
            self._state = replace(self._state, **changes)

    def _on_person(self, msg: PersonSeen) -> None:
        self._update(person_x=msg.x, person_y=msg.y, person_at=self._clock())

    def _on_head(self, msg: HeadTurned) -> None:
        self._update(head_x=msg.x)

    def _on_expression(self, msg: SetExpression) -> None:
        if msg.name in EXPRESSIONS:
            self._update(expression=msg.name)

    def _on_say(self, msg: Say) -> None:
        self._pending[msg.utterance_id] = msg.text
        while len(self._pending) > 32:
            self._pending.pop(next(iter(self._pending)))

    def _on_speech_started(self, msg: SpeechStarted) -> None:
        text = self._pending.pop(msg.utterance_id, None)
        if text is not None and msg.continues and self._speaking is not None:
            _, chars, started = self._speaking
            joined = f"{self._state.robot_caption} {text}".strip()
            self._speaking = (msg.utterance_id, chars + len(text) + 1, started)
            self._update(robot_caption=joined)
        elif text is not None:
            now = self._clock()
            self._speaking = (msg.utterance_id, len(text), now)
            self._update(robot_caption=text, caption_at=now, caption_done=False)

    def _on_speech_finished(self, msg: SpeechFinished) -> None:
        if self._speaking is None or self._speaking[0] != msg.utterance_id:
            return
        _, chars, started = self._speaking
        self._speaking = None
        took = self._clock() - started
        changes: dict[str, object] = {"caption_done": True}
        if took > 1.0 and chars >= 20:
            cps = max(8.0, min(30.0, chars / took))
            changes["speech_cps"] = 0.6 * self._state.speech_cps + 0.4 * cps
        self._update(**changes)

    def _on_listen(self, _: Listen) -> None:
        self._update(listening=True)

    def _on_stop_listening(self, _: StopListening) -> None:
        self._update(listening=False, user_talking=False)

    def _on_turn_ended(self, _: UserTurnEnded) -> None:
        self._update(listening=False, user_talking=False, mood="", robot_caption="")

    def _on_mood(self, msg: ShowMood) -> None:
        self._update(mood=msg.name, mood_at=self._clock())

    def _on_user_speech(self, _: UserSpeechStarted) -> None:
        self._update(user_talking=True, cue="perk", cue_at=self._clock())

    def _cue(self, name: str) -> None:
        self._update(cue=name, cue_at=self._clock())

    def _on_phase(self, msg: PhaseChanged) -> None:
        changes: dict[str, object] = {"phase": msg.new}
        if msg.new is not Phase.LISTENING:
            changes.update(listening=False, user_talking=False)
        if msg.new not in (Phase.ASKING, Phase.LISTENING, Phase.ACKNOWLEDGING):
            changes["mood"] = ""
        if msg.new in (Phase.IDLE, Phase.PREPARING):
            changes.update(robot_caption="")
        if msg.new is Phase.IDLE:
            changes.update(report=None, session_id="")
        self._update(**changes)

    def _on_gesture(self, msg: Gesture) -> None:
        if msg.name == "nod":
            self._update(nod_at=self._clock())
        elif msg.name == "wave":
            self._cue("greet")

    def _on_report(self, msg: ReportReady) -> None:
        self._update(
            report=msg.report, session_id=msg.session_id, cue="report", cue_at=self._clock()
        )
