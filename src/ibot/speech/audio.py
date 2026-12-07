from __future__ import annotations

import logging
import math
import queue
import threading
from collections.abc import Iterable

import numpy as np
import sounddevice as sd
import soxr

from ibot.speech import SAMPLE_RATE

log = logging.getLogger(__name__)

_DC_RATE = 0.05
_ANSWER_PEAK = 0.5
_MAX_ANSWER_GAIN_DB = 30.0


def resample(samples: np.ndarray, src: int, dst: int) -> np.ndarray:
    samples = samples.astype(np.float32, copy=False)
    if src == dst or samples.size == 0:
        return samples
    return soxr.resample(samples, src, dst).astype(np.float32, copy=False)


def dbfs(level: float) -> float:
    return 20 * math.log10(level) if level > 0 else -math.inf


def peak_level(samples: np.ndarray) -> float:
    if not samples.size:
        return 0.0
    return float(np.percentile(np.abs(samples), 99.9))


def normalized(samples: np.ndarray) -> np.ndarray:
    if not samples.size:
        return samples.astype(np.float32)
    centred = samples.astype(np.float32) - np.float32(samples.mean())
    peak = peak_level(centred)
    if peak <= 0:
        return centred
    gain = np.float32(min(_ANSWER_PEAK / peak, 10 ** (_MAX_ANSWER_GAIN_DB / 20)))
    return np.clip(centred * gain, -1.0, 1.0)


def _device(name: str, kind: str) -> int | None:
    if not name:
        return None
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i
    log.warning("audio %s device %r not found; using the default", kind, name)
    return None


def _input_format(index: int | None, info: dict) -> tuple[int, int]:
    native = int(info["default_samplerate"])
    channels = max(1, int(info["max_input_channels"]))
    for rate, count in ((SAMPLE_RATE, 1), (native, 1), (SAMPLE_RATE, channels), (native, channels)):
        try:
            sd.check_input_settings(device=index, samplerate=rate, channels=count)
            return rate, count
        except (sd.PortAudioError, ValueError):
            continue
    return native, channels


class InputConditioner:
    def __init__(self, rate: int, gain_db: float = 0.0) -> None:
        self.dc_offset = 0.0
        self._gain = np.float32(10 ** (gain_db / 20))
        self._resampler: soxr.ResampleStream | None = None
        if rate != SAMPLE_RATE:
            self._resampler = soxr.ResampleStream(rate, SAMPLE_RATE, 1, dtype="float32")

    def __call__(self, data: np.ndarray) -> np.ndarray:
        block = data.mean(axis=1, dtype=np.float32) if data.shape[1] > 1 else data[:, 0].copy()
        if self._resampler is not None:
            block = self._resampler.resample_chunk(block)
        if not block.size:
            return block
        self.dc_offset += _DC_RATE * (float(block.mean()) - self.dc_offset)
        block = (block - np.float32(self.dc_offset)) * self._gain
        return np.clip(block, -1.0, 1.0, out=block)


class Microphone:
    def __init__(self, device: str, gain_db: float = 0.0, block_s: float = 0.032) -> None:
        self.frames: queue.Queue[np.ndarray] = queue.Queue(maxsize=2000)
        self.last_peak: float | None = None
        self.dropped = 0
        self.overflows = 0
        index = _device(device, "input")
        info = sd.query_devices(index, "input")
        rate, channels = _input_format(index, info)
        self._conditioner = InputConditioner(rate, gain_db)
        self._stream = sd.InputStream(
            device=index,
            samplerate=rate,
            channels=channels,
            dtype="float32",
            blocksize=int(rate * block_s),
            callback=self._callback,
        )
        log.info(
            "microphone: %s at %d Hz, %d channel(s), gain %+.1f dB",
            info["name"],
            rate,
            channels,
            gain_db,
        )

    @property
    def dc_offset(self) -> float:
        return self._conditioner.dc_offset

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        try:
            self._stream.stop()
        finally:
            self._stream.close()

    def flush(self) -> None:
        self.dropped = self.overflows = 0
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                return

    def _callback(self, data: np.ndarray, frames: int, time, status) -> None:
        if status.input_overflow:
            self.overflows += 1
        self.last_peak = float(np.max(np.abs(data)))
        block = self._conditioner(data)
        if not block.size:
            return
        try:
            self.frames.put_nowait(block)
        except queue.Full:
            self.dropped += 1


class Speaker:
    def __init__(self, device: str) -> None:
        self._index = _device(device, "output")
        info = sd.query_devices(self._index, "output")
        self.rate = int(info["default_samplerate"])
        self.channels = _output_channels(self._index, self.rate, int(info["max_output_channels"]))
        self.level = 0.0
        self._lock = threading.Lock()
        self._buffer = np.zeros(0, dtype=np.float32)
        self._pos = 0
        self._done = threading.Event()
        self._done.set()
        self._stopped = False
        self._closed = False
        self._streaming = False
        self._stream = sd.OutputStream(
            device=self._index,
            samplerate=self.rate,
            channels=self.channels,
            dtype="float32",
            blocksize=int(self.rate * 0.02),
            callback=self._callback,
        )
        self._stream.start()
        log.info("speaker: %s at %d Hz, %d channel(s)", info["name"], self.rate, self.channels)

    def play_blocking(self, samples: np.ndarray, rate: int) -> bool:
        return self.play_stream([samples], rate)

    def play_stream(self, chunks: Iterable[np.ndarray], rate: int) -> bool:
        resampler = None
        if rate != self.rate:
            resampler = soxr.ResampleStream(rate, self.rate, 1, dtype="float32")
        with self._lock:
            if self._closed:
                return False
            self._buffer = np.zeros(0, dtype=np.float32)
            self._pos = 0
            self._stopped = False
            self._streaming = True
            self._done.clear()
        try:
            for chunk in chunks:
                chunk = np.asarray(chunk, dtype=np.float32)
                if resampler is not None:
                    chunk = resampler.resample_chunk(chunk)
                if not self._append(chunk):
                    break
            if resampler is not None:
                self._append(resampler.resample_chunk(np.zeros(0, np.float32), last=True))
        except Exception as e:
            log.warning("voice stream broke off: %s", e)
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()
            with self._lock:
                self._streaming = False
                if self._pos >= self._buffer.size:
                    self._done.set()
        self._done.wait()
        return not self._stopped

    def _append(self, chunk: np.ndarray) -> bool:
        with self._lock:
            if self._stopped or self._closed:
                return False
            self._buffer = np.concatenate([self._buffer[self._pos :], chunk])
            self._pos = 0
            return True

    def stop(self) -> None:
        with self._lock:
            self._buffer = np.zeros(0, dtype=np.float32)
            self._pos = 0
            self._stopped = True
            self.level = 0.0
            self._done.set()

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self.stop()
        self._stream.stop()
        self._stream.close()

    def _callback(self, out: np.ndarray, frames: int, time, status) -> None:
        with self._lock:
            chunk = self._buffer[self._pos : self._pos + frames]
            self._pos += chunk.size
            out[: chunk.size] = chunk[:, None]
            out[chunk.size :] = 0
            self.level = float(np.sqrt(np.mean(chunk**2))) if chunk.size else 0.0
            if self._pos >= self._buffer.size and not self._streaming and not self._done.is_set():
                self._done.set()


def _output_channels(index: int | None, rate: int, available: int) -> int:
    for channels in (1, 2):
        if channels > max(1, available):
            break
        try:
            sd.check_output_settings(device=index, samplerate=rate, channels=channels)
            return channels
        except Exception:
            continue
    return max(1, min(2, available))
