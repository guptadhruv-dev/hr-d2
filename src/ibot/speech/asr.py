from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import sherpa_onnx

from ibot.speech import SAMPLE_RATE
from ibot.speech.audio import normalized

log = logging.getLogger(__name__)


def _first(directory: Path, pattern: str) -> str:
    matches = sorted(directory.glob(pattern))
    int8 = [m for m in matches if ".int8." in m.name]
    chosen = (int8 or matches)[:1]
    if not chosen:
        raise FileNotFoundError(f"{directory}/{pattern}")
    return str(chosen[0])


def make_vad(model: Path, threshold: float) -> sherpa_onnx.VoiceActivityDetector:
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(model)
    config.silero_vad.threshold = threshold
    config.silero_vad.min_silence_duration = 0.25
    config.silero_vad.min_speech_duration = 0.1
    config.sample_rate = SAMPLE_RATE
    config.num_threads = 1
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=600)


def pcm16(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class MacTranscriber:
    def __init__(self, url: str, timeout_s: float, probe_interval_s: float = 5.0) -> None:
        self._http = httpx.AsyncClient(base_url=url.rstrip("/"))
        self._timeout = timeout_s
        self._interval = probe_interval_s
        self._up: bool | None = None
        self._checked = 0.0

    async def available(self, fresh: bool = False) -> bool:
        if not fresh and self._up is not None and time.monotonic() - self._checked < self._interval:
            return self._up
        try:
            r = await self._http.get("/health", timeout=1.0)
            self._set(r.status_code == 200)
        except httpx.HTTPError:
            self._set(False)
        return bool(self._up)

    async def transcribe(self, samples: np.ndarray) -> str:
        try:
            r = await self._http.post(
                "/v1/transcribe",
                content=pcm16(samples),
                headers={"Content-Type": f"audio/L16; rate={SAMPLE_RATE}"},
                timeout=self._timeout,
            )
            r.raise_for_status()
            self._set(True)
            return str(r.json()["text"])
        except (httpx.HTTPError, KeyError, ValueError):
            self._set(False)
            raise

    async def aclose(self) -> None:
        await self._http.aclose()

    def _set(self, up: bool) -> None:
        self._up = up
        self._checked = time.monotonic()


class LocalParakeet:
    def __init__(self, directory: Path, threads: int) -> None:
        self._directory = directory
        self._threads = threads
        self._recognizer: sherpa_onnx.OfflineRecognizer | None = None
        self._lock = threading.Lock()

    def _load(self) -> sherpa_onnx.OfflineRecognizer:
        if self._recognizer is None:
            d = self._directory
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=_first(d, "encoder*.onnx"),
                decoder=_first(d, "decoder*.onnx"),
                joiner=_first(d, "joiner*.onnx"),
                tokens=str(d / "tokens.txt"),
                num_threads=self._threads,
                model_type="nemo_transducer",
            )
        return self._recognizer

    def warm(self) -> None:
        with self._lock:
            self._load()

    def transcribe_blocking(self, samples: np.ndarray) -> str:
        with self._lock:
            recognizer = self._load()
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            recognizer.decode_stream(stream)
            return stream.result.text.strip()

    async def transcribe(self, samples: np.ndarray) -> str:
        return await asyncio.to_thread(self.transcribe_blocking, samples)


class AccurateTranscriber:
    def __init__(
        self, mac: MacTranscriber | None, local: LocalParakeet | None, wait_s: float = 0.0
    ) -> None:
        self._mac = mac
        self._local = local
        self._wait_s = wait_s

    async def _mac_up(self) -> bool:
        if self._mac is None:
            return False
        if await self._mac.available():
            return True
        if self._wait_s <= 0:
            return False
        log.warning("Mac ears unreachable; waiting up to %.0fs for them", self._wait_s)
        deadline = time.monotonic() + self._wait_s
        while time.monotonic() < deadline:
            await asyncio.sleep(1.0)
            if await self._mac.available(fresh=True):
                log.info("Mac ears are back")
                return True
        return False

    async def transcribe(self, samples: np.ndarray) -> str:
        started = time.monotonic()
        samples = normalized(samples)
        if await self._mac_up():
            try:
                text = await self._mac.transcribe(samples)
                log.info(
                    "Mac Parakeet: %.1fs of audio in %.2fs",
                    samples.size / SAMPLE_RATE,
                    time.monotonic() - started,
                )
                return text
            except Exception as e:
                log.warning("Mac transcription failed (%s); using the Pi", e)
        if self._local is not None:
            text = await self._local.transcribe(samples)
            log.info(
                "Pi Parakeet: %.1fs of audio in %.2fs",
                samples.size / SAMPLE_RATE,
                time.monotonic() - started,
            )
            return text
        log.error("no transcriber available: the Mac is unreachable and there is no local Parakeet")
        return ""
