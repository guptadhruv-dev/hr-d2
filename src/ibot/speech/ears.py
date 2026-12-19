from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
import uuid
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field, replace

import numpy as np
import soxr

from ibot.bus import Bus
from ibot.config import SpeechConfig
from ibot.messages import (
    AnswerCaptureChanged,
    Listen,
    NoResponse,
    StopListening,
    UserSpeechStarted,
    UserTurnEnded,
)
from ibot.models import Answer
from ibot.speech import SAMPLE_RATE
from ibot.speech.asr import AccurateTranscriber, make_vad
from ibot.speech.audio import Microphone, dbfs, peak_level
from ibot.speech.turns import TurnDetector, TurnState, TurnTiming

log = logging.getLogger(__name__)

_ECHO_GUARD_S = 0.15
_PRE_ROLL_S = 0.5
_TRANSCRIBE_TIMEOUT_S = 60.0
_QUIET_DBFS = -30.0
_CLIPPED_SHARE = 0.001


@dataclass(slots=True)
class _Capture:
    event: AnswerCaptureChanged
    timing: TurnTiming
    frames: queue.Queue[np.ndarray] = field(default_factory=lambda: queue.Queue(maxsize=96))
    finished: threading.Event = field(default_factory=threading.Event)
    dropped: int = 0


class PhoneAudio:
    def __init__(self, source_rate: int) -> None:
        self._source_rate = source_rate
        self._turn_id = 0
        self._resampler: soxr.ResampleStream | None = None

    def decode(self, turn_id: int, pcm: bytes, *, last: bool = False) -> np.ndarray:
        if self._turn_id != turn_id:
            self._resampler = None
            if self._source_rate != SAMPLE_RATE:
                self._resampler = soxr.ResampleStream(
                    self._source_rate, SAMPLE_RATE, 1, dtype="float32"
                )
            self._turn_id = turn_id
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        if self._resampler is not None:
            samples = self._resampler.resample_chunk(samples, last=last)
            if last:
                self._turn_id = 0
        return samples


class MicEars:
    def __init__(
        self,
        bus: Bus,
        cfg: SpeechConfig,
        mic: Microphone | None,
        transcriber: AccurateTranscriber,
    ) -> None:
        self._bus = bus
        self._cfg = cfg
        self._mic = mic
        self._transcriber = transcriber
        self._timing = TurnTiming(
            end_of_turn_s=cfg.end_of_turn_s,
            no_speech_timeout_s=cfg.no_speech_timeout_s,
            max_answer_s=cfg.max_answer_s,
            max_turn_s=cfg.max_turn_s,
        )
        self._vad = make_vad(cfg.vad_model, cfg.vad_threshold)
        self._turn_id = 0
        self._capture: _Capture | None = None
        self._commands: queue.Queue[_Capture | None] = queue.Queue()
        self.listening = False
        self._loop = asyncio.get_running_loop()
        bus.subscribe(Listen, self._on_listen, name="ears")
        bus.subscribe(StopListening, self._on_stop, name="ears-stop")
        self._thread = threading.Thread(target=self._run, name="ears", daemon=True)
        self._thread.start()

    @property
    def capture(self) -> AnswerCaptureChanged | None:
        return self._capture.event if self._capture else None

    def _on_listen(self, msg: Listen) -> None:
        self._on_stop()
        self._turn_id += 1
        settings = msg.settings
        timing = self._timing
        source = settings.audio_source if settings else "robot"
        if settings is not None:
            timing = replace(
                timing,
                auto_continue=settings.auto_continue,
                end_of_turn_s=settings.answer_silence_s or timing.end_of_turn_s,
            )
        event = AnswerCaptureChanged(
            msg.session_id, self._turn_id, False, source, timing.auto_continue
        )
        self._capture = _Capture(event, timing)
        self._commands.put(self._capture)

    def _on_stop(self, _: StopListening | None = None) -> None:
        if self._capture is not None:
            self._set_active(self._capture, False)
            self._capture = None

    def close(self) -> None:
        self._on_stop()
        self._commands.put(None)

    def finish(self, session_id: str, turn_id: int, source: str) -> bool:
        capture = self._matching_capture(session_id, turn_id, source)
        if capture is None:
            return False
        capture.finished.set()
        return True

    def feed_phone(
        self, session_id: str, turn_id: int, pcm: bytes, decoder: PhoneAudio, *, last: bool = False
    ) -> None:
        capture = self._matching_capture(session_id, turn_id, "phone")
        if capture is None or capture.event.limit_reached:
            return
        samples = decoder.decode(turn_id, pcm, last=last)
        for start in range(0, samples.size, 512):
            try:
                capture.frames.put_nowait(samples[start : start + 512])
            except queue.Full:
                capture.dropped += 1

    def _matching_capture(self, session_id: str, turn_id: int, source: str) -> _Capture | None:
        capture = self._capture
        if capture is not None and (
            capture.event.active
            and capture.event.session_id == session_id
            and capture.event.turn_id == turn_id
            and capture.event.audio_source == source
            and not capture.finished.is_set()
        ):
            return capture
        return None

    def _set_active(self, capture: _Capture, active: bool) -> None:
        if capture is self._capture and capture.event.active != active:
            capture.event = replace(capture.event, active=active)
            self.listening = active
            self._bus.publish(capture.event)

    def _notify_limit(self, capture: _Capture) -> None:
        if capture is self._capture:
            capture.event = replace(capture.event, limit_reached=True)
            self._bus.publish(capture.event)

    def _complete(self, capture: _Capture, answer: Answer | None) -> None:
        if capture is self._capture:
            self._on_stop()
            self._bus.publish(UserTurnEnded(answer) if answer is not None else NoResponse())

    def _run(self) -> None:
        while True:
            capture = self._commands.get()
            if capture is None:
                return
            if capture is self._capture:
                try:
                    answer = self._listen(capture)
                except Exception:
                    log.exception("listening failed")
                    answer = None
                if capture is self._capture:
                    with suppress(RuntimeError):
                        self._loop.call_soon_threadsafe(self._complete, capture, answer)

    def _listen(self, capture: _Capture) -> Answer | None:
        rate = SAMPLE_RATE
        phone = capture.event.audio_source == "phone"
        mic = None if phone else self._mic
        if not phone and mic is None:
            return None
        deadline = time.monotonic() + capture.timing.max_turn_s
        time.sleep(_ECHO_GUARD_S)
        if mic is not None:
            mic.flush()
        self._vad.reset()
        detector = TurnDetector(capture.timing)
        frames = capture.frames if mic is None else mic.frames
        audio: deque[np.ndarray] = deque()
        audio_start = 0
        pre_roll = int((_PRE_ROLL_S + capture.timing.min_speech_s + 0.25) * rate)
        heard = 0
        announced = False
        self._loop.call_soon_threadsafe(self._set_active, capture, True)
        while capture is self._capture:
            if capture.finished.is_set() and (not phone or frames.empty()):
                break
            if time.monotonic() >= deadline:
                log.warning("turn reached %.0fs; ending it", capture.timing.max_turn_s)
                break
            try:
                block = frames.get(timeout=0.1)
            except queue.Empty:
                continue
            audio.append(block)
            heard += block.size
            self._vad.accept_waveform(block)
            is_speech = self._vad.is_speech_detected()
            while not self._vad.empty():
                self._vad.pop()
            state = detector.update(heard / rate, is_speech, block.size / rate)
            if state is TurnState.SPEAKING and not announced:
                announced = True
                self._bus.publish_threadsafe(UserSpeechStarted())
            if state is TurnState.NO_RESPONSE:
                return None
            if state is TurnState.ENDED:
                if not capture.timing.auto_continue:
                    self._loop.call_soon_threadsafe(self._notify_limit, capture)
                    while capture is self._capture and not capture.finished.wait(0.1):
                        if time.monotonic() >= deadline:
                            log.warning(
                                "no Continue within %.0fs; ending the turn",
                                capture.timing.max_turn_s,
                            )
                            break
                break
            if state is TurnState.WAITING:
                while audio and heard - audio_start - audio[0].size >= pre_roll:
                    audio_start += audio.popleft().size
        if capture is not self._capture or detector.speech_start is None:
            return None
        self._loop.call_soon_threadsafe(self._set_active, capture, False)
        lost = capture.dropped + getattr(mic, "dropped", 0) + getattr(mic, "overflows", 0)
        if lost:
            log.warning("mic lost %d audio blocks during this answer", lost)
        assert detector.speech_start is not None and detector.speech_end is not None
        begin = max(0, int((detector.speech_start - _PRE_ROLL_S) * rate) - audio_start)
        clip = np.concatenate(list(audio))[begin:]
        level = dbfs(peak_level(clip))
        if not phone:
            _check_level(clip, level)
        started = time.monotonic()
        text = self._transcribe(clip)
        if capture is not self._capture:
            return None
        answer = Answer(
            text=text,
            thinking_s=round(detector.speech_start, 2),
            duration_s=round(detector.speech_end - detector.speech_start, 2),
            audio_id=uuid.uuid4().hex[:12],
        )
        log.info(
            "answer %.1fs after %.1fs thinking, peak %.0f dBFS, transcribed in %.2fs: %s",
            answer.duration_s,
            answer.thinking_s,
            level,
            time.monotonic() - started,
            answer.text or "(no transcript)",
        )
        return answer

    def _transcribe(self, clip: np.ndarray) -> str:
        job = asyncio.run_coroutine_threadsafe(self._transcriber.transcribe(clip), self._loop)
        try:
            return " ".join(job.result(_TRANSCRIBE_TIMEOUT_S).split())
        except Exception:
            job.cancel()
            log.exception("transcription failed")
            return ""


def _check_level(clip: np.ndarray, level: float) -> None:
    clipped = float(np.mean(np.abs(clip) >= 0.999))
    if clipped > _CLIPPED_SHARE:
        log.warning(
            "the robot mic clipped on %.1f%% of this answer; lower speech.input_gain_db",
            clipped * 100,
        )
    elif level < _QUIET_DBFS:
        log.warning(
            "this answer peaked at %.0f dBFS on the robot mic; raise speech.input_gain_db "
            "(tools/check_audio.py suggests a value) or move the mic closer",
            level,
        )
