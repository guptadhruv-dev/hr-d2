from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TurnState(StrEnum):
    WAITING = "waiting"
    SPEAKING = "speaking"
    ENDED = "ended"
    NO_RESPONSE = "no_response"


@dataclass(frozen=True, slots=True)
class TurnTiming:
    end_of_turn_s: float
    no_speech_timeout_s: float
    max_answer_s: float
    min_speech_s: float = 0.25
    auto_continue: bool = True
    max_turn_s: float = 540.0


class TurnDetector:
    def __init__(self, timing: TurnTiming) -> None:
        self._t = timing
        self.state = TurnState.WAITING
        self.speech_start: float | None = None
        self.speech_end: float | None = None
        self._speech_total = 0.0

    def update(self, now: float, is_speech: bool, frame_s: float) -> TurnState:
        if self.state in (TurnState.ENDED, TurnState.NO_RESPONSE):
            return self.state
        if is_speech:
            self._speech_total += frame_s
            if self.speech_start is None and self._speech_total >= self._t.min_speech_s:
                self.speech_start = now - self._speech_total
                self.state = TurnState.SPEAKING
            if self.speech_start is not None:
                self.speech_end = now
        if self.state is TurnState.WAITING:
            if self._t.auto_continue and now >= self._t.no_speech_timeout_s:
                self.state = TurnState.NO_RESPONSE
            return self.state
        assert self.speech_start is not None and self.speech_end is not None
        if now - self.speech_start >= self._t.max_answer_s or (
            self._t.auto_continue and now - self.speech_end >= self._t.end_of_turn_s
        ):
            self.state = TurnState.ENDED
        return self.state
