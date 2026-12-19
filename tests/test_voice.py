from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import numpy as np
import pytest

from ibot.bus import Bus
from ibot.config import load_config
from ibot.messages import Say, SpeechFinished
from ibot.speech.voice import MacSynth, Voice, open_line

HEALTH = {"status": "ok", "model": "m/x", "voice": "v", "sample_rate": 24000}


def _cfg(tmp_path: Path):
    return load_config(
        overrides={"speech": {"tts_cache_dir": str(tmp_path), "mac_voice_url": "http://mac"}}
    ).speech


class Synth:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        self.calls.append(text)
        return np.full(10, 0.5, np.float32), 24000

    def warm(self, texts) -> None:
        pass

    def close(self) -> None:
        pass


class Speaker:
    level = 0.0

    def play_stream(self, chunks, rate: int) -> bool:
        list(chunks)
        return True

    def stop(self) -> None:
        pass


class BrokenMac:
    def available(self) -> bool:
        raise TypeError("unexpected health reply")

    def close(self) -> None:
        pass


def test_mac_voice_streams_odd_chunks_and_caches(tmp_path: Path) -> None:
    pcm = (np.arange(-50, 51, dtype="<i2") * 300).tobytes()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json=HEALTH)
        calls.append(request)
        pieces = [pcm[:3], pcm[3:100], pcm[100:]]
        return httpx.Response(200, headers={"X-Sample-Rate": "24000"}, content=iter(pieces))

    mac = MacSynth(_cfg(tmp_path), transport=httpx.MockTransport(handler))
    assert mac.available()
    audio = np.concatenate(list(mac.open("Alright.")))
    expected = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768.0
    assert np.allclose(audio, expected)
    again = np.concatenate(list(mac.open("Alright.")))
    assert np.allclose(again, expected) and len(calls) == 1


def test_falls_back_to_kokoro_when_mac_fails(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json=HEALTH)
        return httpx.Response(500)

    mac = MacSynth(_cfg(tmp_path), transport=httpx.MockTransport(handler))
    synth = Synth()
    chunks, rate = open_line("Okay.", synth, mac)
    assert rate == 24000 and np.concatenate(list(chunks)).size == 10
    assert synth.calls == ["Okay."] and not mac.available()


def test_unreachable_mac_uses_kokoro(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    mac = MacSynth(_cfg(tmp_path), transport=httpx.MockTransport(handler))
    synth = Synth()
    chunks, _ = open_line("I see.", synth, mac)
    assert list(chunks) and synth.calls == ["I see."]


def test_without_kokoro_a_down_mac_gives_silence(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    mac = MacSynth(_cfg(tmp_path), transport=httpx.MockTransport(handler))
    chunks, rate = open_line("First. Second.", None, mac)
    assert rate == 24000 and not np.concatenate(list(chunks)).any()


@pytest.mark.asyncio
async def test_voice_without_kokoro_still_finishes_lines(tmp_path: Path) -> None:
    bus = Bus()
    finished: list[str] = []
    bus.subscribe(SpeechFinished, lambda m: finished.append(m.utterance_id))
    voice = Voice(bus, _cfg(tmp_path), Speaker(), None, BrokenMac())
    bus.publish(Say("u1", "Hello."))
    for _ in range(100):
        if finished:
            break
        await asyncio.sleep(0.01)
    assert finished == ["u1"]
    await voice.close()
    await bus.close()


@pytest.mark.asyncio
async def test_voice_finishes_the_line_and_keeps_working_after_a_failure(tmp_path: Path) -> None:
    bus = Bus()
    finished: list[str] = []
    bus.subscribe(SpeechFinished, lambda m: finished.append(m.utterance_id))
    voice = Voice(bus, _cfg(tmp_path), Speaker(), Synth(), BrokenMac())
    bus.publish(Say("u1", "Hello."))
    bus.publish(Say("u2", "Next."))
    for _ in range(100):
        if len(finished) == 2:
            break
        await asyncio.sleep(0.01)
    assert finished == ["u1", "u2"]
    await voice.close()
    await bus.close()
