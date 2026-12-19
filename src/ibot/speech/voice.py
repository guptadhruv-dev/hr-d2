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
import soxr

from ibot.bus import Bus
from ibot.config import SpeechConfig
from ibot.engine.lines import all_lines, warm_lines
from ibot.messages import PlanReady, Say, SpeechFinished, SpeechStarted, StopSpeaking
from ibot.speech.audio import Speaker

log = logging.getLogger(__name__)

_JOIN_MAX_LINES = 4
_JOIN_MAX_CHARS = 600
_PIECE_CHARS = 400
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


_CLEANUP = (
    (re.compile(r"(\d)\s*[–—]\s*(\d)"), r"\1 to \2"),
    (re.compile(r"\s*[—–]\s*|\s+-+\s+"), ", "),
    (re.compile(r"\s*;\s*"), ". "),
    (re.compile(r"[\"“”]"), ""),
    (re.compile(r"(\d)\s*%"), r"\1 percent"),
    (re.compile(r"\s+&\s+"), " and "),
    (re.compile(r"\be\.g\.,?", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.,?", re.IGNORECASE), "that is"),
    (re.compile(r"\s*,(?:\s*,)+"), ","),
    (re.compile(r",\s*([.!?])"), r"\1"),
    (re.compile(r"\s{2,}"), " "),
)


def spoken(text: str, pronunciations: Iterable[tuple[str, str]]) -> str:
    for pattern, replacement in _CLEANUP:
        text = pattern.sub(replacement, text)
    text = text.strip(" ,")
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

    @property
    def up(self) -> bool:
        return self._up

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
            log.info("Mac voice %s", "available" if up else "unavailable")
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
        synth: KokoroSynth | None,
        mac: MacSynth | None = None,
    ) -> None:
        self._bus = bus
        self._speaker = speaker
        self._synth = synth
        self._mac = mac
        self._join = cfg.join_lines
        self._closed = threading.Event()
        self._queue: asyncio.Queue[Say] = asyncio.Queue()
        self._generation = 0
        bus.subscribe(Say, self._queue.put_nowait, name="voice")
        bus.subscribe(StopSpeaking, self._on_stop, name="voice-stop")
        loop = asyncio.get_running_loop()
        self._worker = loop.create_task(self._run(), name="voice")
        if mac is not None:
            threading.Thread(target=self._warm_mac, name="voice-warm", daemon=True).start()
        elif synth is not None:
            bus.subscribe(PlanReady, self._on_plan, name="voice-presynth")
            loop.run_in_executor(None, synth.warm, [line.text for line in all_lines()])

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

    def _warm_mac(self) -> None:
        try:
            self._warm_mac_lines()
        except Exception as e:
            log.warning("Mac voice pre-synthesis stopped (%s)", e)

    def _warm_mac_lines(self) -> None:
        mac = self._mac
        assert mac is not None
        texts = list(dict.fromkeys(line.text for line in warm_lines()))
        for _ in range(60):
            if self._closed.is_set():
                return
            if mac.available():
                break
            self._closed.wait(10.0)
        else:
            return
        for text in texts:
            if self._closed.is_set() or not mac.available():
                return
            try:
                for _ in mac.open(text):
                    pass
            except Exception as e:
                log.debug("could not pre-synthesise %r on the Mac (%s)", text, e)
                return
        log.info("Mac voice: %d short lines ready", len(texts))

    def _batch(self, first: Say) -> list[Say]:
        batch = [first]
        if not (self._join and getattr(self._mac, "up", False) is True):
            return batch
        size = len(first.text)
        while not self._queue.empty() and len(batch) < _JOIN_MAX_LINES:
            nxt = self._queue.get_nowait()
            batch.append(nxt)
            size += len(nxt.text)
            if size > _JOIN_MAX_CHARS:
                break
        return batch

    async def _run(self) -> None:
        while True:
            batch = self._batch(await self._queue.get())
            generation = self._generation
            try:
                finished = await self._speak(batch, generation)
            except Exception:
                log.exception("could not say %r", batch[0].text[:60])
                finished = True
            if finished and generation == self._generation:
                for say in batch:
                    self._bus.publish(SpeechFinished(say.utterance_id))

    async def _speak(self, batch: list[Say], generation: int) -> bool:
        text = " ".join(say.text.strip() for say in batch)
        chunks, rate = await asyncio.to_thread(open_line, text, self._synth, self._mac)
        if generation != self._generation:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()
            return False
        log.info("robot: %s", text)
        for i, say in enumerate(batch):
            self._bus.publish(SpeechStarted(say.utterance_id, continues=i > 0))
        return await asyncio.to_thread(self._speaker.play_stream, chunks, rate)

    async def close(self) -> None:
        self._closed.set()
        if self._synth is not None:
            self._synth.close()
        self._worker.cancel()
        if self._mac is not None:
            self._mac.close()


def speech_pieces(text: str, limit: int = _PIECE_CHARS) -> list[str]:
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text.strip()):
        while len(sentence) > limit:
            comma = sentence.rfind(", ", 0, limit)
            cut = comma + 1 if comma > limit // 2 else sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces or [text]


def open_line(text: str, synth, mac: MacSynth | None) -> tuple[Iterator[np.ndarray], int]:
    pieces = speech_pieces(text)
    first, rate = _open_piece(pieces[0], synth, mac)
    if len(pieces) == 1:
        return first, rate
    return _chain(first, pieces[1:], rate, synth, mac), rate


def _chain(first, rest: list[str], rate: int, synth, mac) -> Iterator[np.ndarray]:
    yield from first
    for piece in rest:
        chunks, piece_rate = _open_piece(piece, synth, mac)
        try:
            for chunk in chunks:
                yield chunk if piece_rate == rate else soxr.resample(chunk, piece_rate, rate)
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()


def _open_piece(text: str, synth, mac: MacSynth | None) -> tuple[Iterator[np.ndarray], int]:
    if mac is not None and mac.available():
        try:
            return mac.open(text), mac.rate
        except Exception as e:
            log.warning("Mac voice failed (%s) for %r", e, text[:40])
    if synth is None:
        log.error("no voice for %r: the Mac voice is down and Kokoro is not installed", text[:60])
        return iter([np.zeros(1, dtype=np.float32)]), 24000
    try:
        samples, rate = synth.synth(text)
    except Exception:
        log.exception("TTS failed for %r", text[:60])
        samples, rate = np.zeros(1, dtype=np.float32), 24000
    return iter([samples]), rate
