from __future__ import annotations

import argparse
import asyncio
import sys
import time
import wave
from pathlib import Path

import numpy as np

from ibot.config import load_config
from ibot.speech import SAMPLE_RATE
from ibot.speech.asr import LocalParakeet, MacTranscriber
from ibot.speech.audio import Microphone, normalized, resample


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        width, channels = w.getsampwidth(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), np.uint8).reshape(-1, width)
        rate = w.getframerate()
    if width == 1:
        audio = (data[:, 0].astype(np.float32) - 128) / 128
    else:
        padded = np.zeros((data.shape[0], 4), np.uint8)
        padded[:, 4 - width :] = data
        audio = padded.view("<i4")[:, 0].astype(np.float32) / 2**31
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return resample(audio, rate, SAMPLE_RATE)


def record(seconds: float) -> np.ndarray:
    cfg = load_config().speech
    mic = Microphone(cfg.input_device, cfg.input_gain_db)
    mic.start()
    print(f"recording {seconds:.0f}s: say a sentence with a number in it…", flush=True)
    time.sleep(seconds)
    mic.stop()
    blocks = []
    while not mic.frames.empty():
        blocks.append(mic.frames.get_nowait())
    if not blocks:
        raise SystemExit("no audio captured from the microphone")
    return np.concatenate(blocks)


async def main() -> int:
    parser = argparse.ArgumentParser(
        description="Accurate transcription on the Mac and on this machine"
    )
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--mac-local", action="store_true")
    args = parser.parse_args()
    cfg = load_config().asr
    audio = normalized(read_wav(args.wav) if args.wav else record(args.seconds))
    print(f"{audio.size / SAMPLE_RATE:.1f}s of audio")
    mac = MacTranscriber(
        "http://127.0.0.1:8090" if args.mac_local else cfg.mac_url, cfg.mac_timeout_s
    )
    if await mac.available():
        started = time.monotonic()
        text = await mac.transcribe(audio)
        print(f"Mac  {time.monotonic() - started:.2f}s: {text}")
    else:
        print("Mac  not reachable")
    await mac.aclose()
    if cfg.local_model_dir.exists():
        local = LocalParakeet(cfg.local_model_dir, cfg.local_threads)
        started = time.monotonic()
        local.warm()
        print(f"local Parakeet loaded in {time.monotonic() - started:.1f}s")
        started = time.monotonic()
        text = await local.transcribe(audio)
        print(f"local {time.monotonic() - started:.2f}s: {text}")
    else:
        print(f"no local Parakeet at {cfg.local_model_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
