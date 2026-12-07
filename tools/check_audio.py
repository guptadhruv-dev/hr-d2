from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import sounddevice as sd

from ibot.config import load_config
from ibot.speech import SAMPLE_RATE
from ibot.speech.audio import Microphone, Speaker, dbfs, peak_level

TARGET_PEAK_DBFS = -6.0
BLOCK = 512


def main() -> int:
    parser = argparse.ArgumentParser(description="List audio devices, speak a line, record the mic")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--no-speak", action="store_true")
    parser.add_argument("--playback", action="store_true", help="play the recording back")
    args = parser.parse_args()
    cfg = load_config().speech
    print(sd.query_devices())
    print(f"\nconfigured input {cfg.input_device!r}, output {cfg.output_device!r}")
    speaker = Speaker(cfg.output_device)
    if not args.no_speak:
        from ibot.speech.voice import KokoroSynth

        started = time.monotonic()
        samples, rate = KokoroSynth(cfg).synth(
            "Hello, I'm H R D 2. This is a speaker test, one, two, three."
        )
        print(f"TTS {time.monotonic() - started:.2f}s for {samples.size / rate:.1f}s of audio")
        speaker.play_blocking(samples, rate)
    mic = Microphone(cfg.input_device, cfg.input_gain_db)
    mic.start()
    print(
        f"recording {args.seconds:.0f}s: stay quiet for the first second, then answer a question "
        "at your normal interview voice and distance…",
        flush=True,
    )
    time.sleep(args.seconds)
    mic.stop()
    blocks = []
    while not mic.frames.empty():
        blocks.append(mic.frames.get_nowait())
    audio = np.concatenate(blocks) if blocks else np.zeros(1, np.float32)
    report(audio, cfg.input_gain_db, mic.dc_offset)
    if args.playback:
        speaker.play_blocking(audio, SAMPLE_RATE)
    speaker.close()
    return 0


def report(audio: np.ndarray, gain_db: float, dc_offset: float) -> None:
    usable = audio[: audio.size // BLOCK * BLOCK].reshape(-1, BLOCK)
    block_rms = np.sqrt(np.mean(usable**2, axis=1)) if usable.size else np.zeros(1)
    noise = dbfs(float(np.percentile(block_rms, 10)))
    peak = dbfs(peak_level(audio))
    clipped = float(np.mean(np.abs(audio) >= 0.999)) * 100
    print(f"captured {audio.size / SAMPLE_RATE:.1f}s at gain {gain_db:+.1f} dB")
    print(f"  speech peak {peak:.0f} dBFS, noise floor {noise:.0f} dBFS, gap {peak - noise:.0f} dB")
    print(f"  clipped {clipped:.2f}% of samples, DC offset removed {dc_offset:+.4f}")
    if not np.isfinite(peak) or peak < -60:
        print("WARNING: the mic looks silent (wrong device, muted, or no permission)")
        return
    if peak - noise < 15:
        print("WARNING: speech is barely above the noise; move the mic closer or away from fans")
    suggested = max(-20.0, min(40.0, gain_db + TARGET_PEAK_DBFS - peak))
    if clipped > 0.1:
        suggested = min(suggested, gain_db - 6.0)
    print(f"suggested: [speech] input_gain_db = {suggested:.0f}   (in config/local.toml)")


if __name__ == "__main__":
    sys.exit(main())
