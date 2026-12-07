from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from ibot.bus import Bus
from ibot.messages import (
    Gesture,
    Listen,
    NoResponse,
    OperatorAction,
    OperatorCommand,
    Say,
    SpeechFinished,
    SpeechStarted,
    UserTurnEnded,
)
from ibot.models import Answer

SIM_WPM = 150.0

ScriptItem = str | Answer | OperatorAction | None


def simulated_answer(text: str, thinking_s: float = 1.5) -> Answer:
    words = max(1, len(text.split()))
    return Answer(text=text, thinking_s=thinking_s, duration_s=words / SIM_WPM * 60)


class InstantVoice:
    def __init__(self, bus: Bus) -> None:
        self._bus = bus
        self.said: list[Say] = []
        self.gestures: list[str] = []
        bus.subscribe(Say, self._on_say, name="instant-voice")
        bus.subscribe(Gesture, lambda g: self.gestures.append(g.name), name="instant-body")

    def _on_say(self, say: Say) -> None:
        self.said.append(say)
        self._bus.publish(SpeechStarted(say.utterance_id))
        self._bus.publish(SpeechFinished(say.utterance_id))

    @property
    def texts(self) -> list[str]:
        return [s.text for s in self.said]


class ScriptedEars:
    def __init__(self, bus: Bus, script: Iterable[ScriptItem]) -> None:
        self._bus = bus
        self._script = deque(script)
        self.listens = 0
        bus.subscribe(Listen, self._on_listen, name="scripted-ears")

    def _on_listen(self, _: Listen) -> None:
        self.listens += 1
        item = self._script.popleft() if self._script else None
        match item:
            case None:
                self._bus.publish(NoResponse())
            case OperatorAction():
                self._bus.publish(OperatorCommand(item))
            case Answer():
                self._bus.publish(UserTurnEnded(item))
            case str():
                self._bus.publish(UserTurnEnded(simulated_answer(item)))
