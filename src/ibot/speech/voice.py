from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import httpx
import numpy as np

from ibot.bus import Bus
from ibot.config import SpeechConfig
from ibot.engine.lines import all_lines
from ibot.messages import PlanReady, Say, SpeechFinished, SpeechStarted, StopSpeaking
from ibot.speech.audio import Speaker

log = logging.getLogger(__name__)


def spoken(text: str, pronunciations: Iterable[tuple[str, str]]) -> str:
    for written, said in pronunciations:
        text = re.sub(rf"(?<!\w){re.escape(written)}(?!\w)", said, text)
    return text


class KokoroSynth:
    def __init__(self, cfg: SpeechConfig) -> None:
        from kokoro_onnx import Kokoro

        self._cfg = cfg
        self._kokoro = Kokoro(str(cfg.tts_model), str(cfg.tts_voices))
        self._g2p = _misaki()
        self._lock = threading.Lock()
        self._closed = threading.Event()
        frontend = "misaki" if self._g2p is not None else "espeak"
        self._cache = (
            cfg.tts_cache_dir / f"{cfg.tts_model.stem}-{cfg.tts_voice}-{cfg.tts_speed}-{frontend}"
        )
        self._cache.mkdir(parents=True, exist_ok=True)

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        said = spoken(text, self._cfg.pronunciations)
        path = self._cache / f"{hashlib.sha1(said.encode()).hexdigest()}.npy"
        cached = _load_cached(path)
        if cached is not None:
            return cached, 24000
        with self._lock:
            cached = _load_cached(path)
            if cached is not None:
                return cached, 24000
            phonemes = self._g2p(said)[0] if self._g2p is not None else said
            samples, rate = self._kokoro.create(
                phonemes,
                voice=self._cfg.tts_voice,
                speed=self._cfg.tts_speed,
                lang="en-us",
                is_phonemes=self._g2p is not None,
            )
            samples = np.asarray(samples, dtype=np.float32)
            if rate != 24000:
                from ibot.speech.audio import resample

                samples = resample(samples, rate, 24000)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, samples)
            tmp.replace(path)
        return samples, 24000

    def warm(self, texts: Iterable[str]) -> None:
        for text in texts:
            if self._closed.is_set():
                return
            try:
                self.synth(text)
            except Exception:
                log.exception("pre-synthesis failed for %r", text[:40])

    def close(self) -> None:
        self._closed.set()


def _load_cached(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        return np.load(path)
    except (OSError, ValueError):
        path.unlink(missing_ok=True)
        return None


def _misaki():
    try:
        from misaki import en, espeak
    except ImportError:
        log.warning("misaki is not installed; Kokoro falls back to espeak pronunciation")
        return None
    return en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False))


class MacSynth:
    def __init__(
        self,
        cfg: SpeechConfig,
        probe_interval_s: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._cfg = cfg
        self._http = httpx.Client(base_url=cfg.mac_voice_url.rstrip("/"), transport=transport)
        self._interval = probe_interval_s
        self._checked = -probe_interval_s
        self._up = False
        self.rate = 24000
        self._cache: Path | None = None

    def available(self) -> bool:
        if time.monotonic() - self._checked < self._interval:
            return self._up
        try:
            r = self._http.get("/health", timeout=1.0)
            r.raise_for_status()
            info = r.json()
            self.rate = int(info["sample_rate"])
            name = re.sub(r"[^\w.-]", "_", f"mac-{info['model']}-{info['voice']}")
            self._cache = self._cfg.tts_cache_dir / name
            self._cache.mkdir(parents=True, exist_ok=True)
            up = True
        except (httpx.HTTPError, KeyError, ValueError, OSError):
            up = False
        if up != self._up:
            log.info(
                "Mac voice %s", "available" if up else "unavailable; using Kokoro on the robot"
            )
        self._up = up
        self._checked = time.monotonic()
        return up

    def open(self, text: str) -> Iterator[np.ndarray]:
        assert self._cache is not None
        said = spoken(text, self._cfg.pronunciations)
        path = self._cache / f"{hashlib.sha1(said.encode()).hexdigest()}.npy"
        cached = _load_cached(path)
        if cached is not None:
            return iter([cached])
        wait = self._cfg.mac_voice_first_audio_s
        request = self._http.build_request(
            "POST", "/v1/speak", json={"text": said}, timeout=httpx.Timeout(wait)
        )
        response = self._http.send(request, stream=True)
        try:
            response.raise_for_status()
            pieces = response.iter_bytes()
            first = next(pieces)
        except BaseException:
            response.close()
            self._up = False
            self._checked = time.monotonic()
            raise
        return self._chunks(response, pieces, first, path)

    def _chunks(self, response, pieces, first: bytes, path: Path) -> Iterator[np.ndarray]:
        audio: list[np.ndarray] = []
        rest = b""
        complete = False
        try:
            for piece in _prepend(first, pieces):
                data = rest + piece
                cut = len(data) - len(data) % 2
                rest = data[cut:]
                chunk = np.frombuffer(data[:cut], dtype="<i2").astype(np.float32) / 32768.0
                if chunk.size:
                    audio.append(chunk)
                    yield chunk
            complete = True
        finally:
            response.close()
            if complete and audio:
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, np.concatenate(audio))
                tmp.replace(path)

    def close(self) -> None:
        self._http.close()


def _prepend(first: bytes, rest: Iterator[bytes]) -> Iterator[bytes]:
    yield first
    yield from rest


class Voice:
    def __init__(
        self,
        bus: Bus,
        cfg: SpeechConfig,
        speaker: Speaker,
        synth: KokoroSynth,
        mac: MacSynth | None = None,
    ) -> None:
        self._bus = bus
        self._speaker = speaker
        self._synth = synth
        self._mac = mac
        self._queue: asyncio.Queue[Say] = asyncio.Queue()
        self._generation = 0
        bus.subscribe(Say, self._queue.put_nowait, name="voice")
        bus.subscribe(StopSpeaking, self._on_stop, name="voice-stop")
        bus.subscribe(PlanReady, self._on_plan, name="voice-presynth")
        self._worker = asyncio.get_running_loop().create_task(self._run(), name="voice")
        asyncio.get_running_loop().run_in_executor(
            None, synth.warm, [line.text for line in all_lines()]
        )

    @property
    def level(self) -> float:
        return self._speaker.level

    def _on_stop(self, _: StopSpeaking) -> None:
        self._generation += 1
        while not self._queue.empty():
            self._queue.get_nowait()
        self._speaker.stop()

    def _on_plan(self, msg: PlanReady) -> None:
        texts = [q.text for q in msg.plan.questions]
        asyncio.get_running_loop().run_in_executor(None, self._synth.warm, texts)

    async def _run(self) -> None:
        while True:
            say = await self._queue.get()
            generation = self._generation
            try:
                finished = await self._speak(say, generation)
            except Exception:
                log.exception("could not say %r", say.text[:60])
                finished = True
            if finished and generation == self._generation:
                self._bus.publish(SpeechFinished(say.utterance_id))

    async def _speak(self, say: Say, generation: int) -> bool:
        chunks, rate = await asyncio.to_thread(open_line, say.text, self._synth, self._mac)
        if generation != self._generation:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()
            return False
        log.info("robot: %s", say.text)
        self._bus.publish(SpeechStarted(say.utterance_id))
        return await asyncio.to_thread(self._speaker.play_stream, chunks, rate)

    async def close(self) -> None:
        self._synth.close()
        self._worker.cancel()
        if self._mac is not None:
            self._mac.close()


def open_line(text: str, synth, mac: MacSynth | None) -> tuple[Iterator[np.ndarray], int]:
    if mac is not None and mac.available():
        try:
            return mac.open(text), mac.rate
        except Exception as e:
            log.warning("Mac voice failed (%s); using Kokoro for %r", e, text[:40])
    try:
        samples, rate = synth.synth(text)
    except Exception:
        log.exception("TTS failed for %r", text[:60])
        samples, rate = np.zeros(1, dtype=np.float32), 24000
    return iter([samples]), rate
