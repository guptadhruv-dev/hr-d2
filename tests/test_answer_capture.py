from __future__ import annotations

import asyncio
import queue
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import CONFIG, settings

from ibot.bus import Bus
from ibot.messages import (
    AnswerCaptureChanged,
    Listen,
    NoResponse,
    StopListening,
    UserTurnEnded,
)
from ibot.speech.ears import MicEars, PhoneAudio


class Vad:
    def reset(self):
        self.speaking = False

    def accept_waveform(self, pcm):
        self.speaking = bool(np.any(pcm))

    def is_speech_detected(self):
        return self.speaking

    def empty(self):
        return True


class Transcriber:
    async def transcribe(self, samples):
        assert np.any(samples)
        return "My test answer."


@pytest.mark.asyncio
async def test_manual_phone_answer_waits_and_rejects_a_stale_turn(monkeypatch):
    monkeypatch.setattr("ibot.speech.ears.make_vad", lambda *_: Vad())
    bus = Bus()
    ears = MicEars(bus, CONFIG.speech, None, Transcriber())
    started = bus.expect(AnswerCaptureChanged, lambda event: event.active)
    ended = bus.expect(UserTurnEnded)
    bus.publish(Listen("q", "web-session", settings(audio_source="phone", auto_continue=False)))
    try:
        turn = await asyncio.wait_for(started, 1)
        decoder = PhoneAudio(16_000)
        assert not ears.finish("wrong-session", turn.turn_id, "phone")
        assert not ears.finish("web-session", turn.turn_id - 1, "phone")
        assert not ears.finish("web-session", turn.turn_id, "robot")
        for level in [1024] * 10 + [0] * 60:
            frame = np.full(512, level, dtype="<i2").tobytes()
            ears.feed_phone("web-session", turn.turn_id, frame, decoder)

        await asyncio.sleep(0.1)
        assert not ended.done()
        assert ears.finish("web-session", turn.turn_id, "phone")
        assert not ears.finish("web-session", turn.turn_id, "phone")
        assert (await asyncio.wait_for(ended, 1)).answer.text == "My test answer."

        started = bus.expect(AnswerCaptureChanged, lambda event: event.active)
        bus.publish(Listen("q2", "web-session", settings(audio_source="phone")))
        next_turn = await asyncio.wait_for(started, 1)
        assert next_turn.turn_id != turn.turn_id
        assert not ears.finish("web-session", turn.turn_id, "phone")
        bus.publish(StopListening())
        await bus.drain()
        assert ears.capture is None
    finally:
        ears.close()
        await bus.close()


@pytest.mark.asyncio
async def test_robot_answer_uses_session_pause_length(monkeypatch):
    monkeypatch.setattr("ibot.speech.ears.make_vad", lambda *_: Vad())
    bus = Bus()
    mic = SimpleNamespace(frames=queue.Queue(), flush=lambda: None)
    ears = MicEars(bus, replace(CONFIG.speech, end_of_turn_s=8), mic, Transcriber())
    started = bus.expect(AnswerCaptureChanged, lambda event: event.active)
    ended = bus.expect(UserTurnEnded)
    bus.publish(Listen("q", "web-session", settings(answer_silence_s=0.5)))
    try:
        await asyncio.wait_for(started, 1)
        for level in [1] * 10 + [0] * 20:
            mic.frames.put(np.full(512, level, dtype=np.float32))
        assert (await asyncio.wait_for(ended, 1)).answer.text == "My test answer."
    finally:
        ears.close()
        await bus.close()


@pytest.mark.asyncio
async def test_a_turn_never_outlasts_its_ceiling(monkeypatch):
    monkeypatch.setattr("ibot.speech.ears.make_vad", lambda *_: Vad())
    bus = Bus()
    ears = MicEars(bus, CONFIG.speech, None, Transcriber())
    ears._timing = replace(ears._timing, max_turn_s=0.4)
    manual = settings(audio_source="phone", auto_continue=False)
    try:
        started = bus.expect(AnswerCaptureChanged, lambda event: event.active)
        ended = bus.expect(UserTurnEnded)
        bus.publish(Listen("q", "web-session", manual))
        turn = await asyncio.wait_for(started, 1)
        decoder = PhoneAudio(16_000)
        for level in [1024] * 10 + [0] * 10:
            frame = np.full(512, level, dtype="<i2").tobytes()
            ears.feed_phone("web-session", turn.turn_id, frame, decoder)
        assert (await asyncio.wait_for(ended, 2)).answer.text == "My test answer."

        silent = bus.expect(NoResponse)
        bus.publish(Listen("q2", "web-session", manual))
        await asyncio.wait_for(silent, 2)
    finally:
        ears.close()
        await bus.close()


def test_phone_resampler_flushes_last_samples_and_resets_for_next_turn():
    decoder = PhoneAudio(48_000)
    pcm = np.full(1_536, 2048, dtype="<i2").tobytes()
    for turn_id in (1, 2):
        pieces = [decoder.decode(turn_id, pcm) for _ in range(3)]
        pieces.append(decoder.decode(turn_id, b"", last=True))
        samples = np.concatenate(pieces)
        assert samples.size == 1536
        assert np.allclose(samples[32:-32], 0.0625, atol=0.001)
