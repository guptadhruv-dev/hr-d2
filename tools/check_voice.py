from __future__ import annotations

import argparse
import sys
import time
import uuid

import numpy as np

from ibot.config import load_config
from ibot.speech.voice import KokoroSynth, MacSynth

LINES = (
    "Alright. You built a transcriber that runs thirty seconds of speech in 0.2 seconds.",
    "I see. Tell me about a time you disagreed with a teammate, and what you did about it.",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Time the Mac voice and Kokoro on the same lines")
    parser.add_argument("--mac-local", action="store_true")
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    overrides = {"speech": {"mac_voice_url": "http://127.0.0.1:8091"}} if args.mac_local else {}
    cfg = load_config(overrides=overrides).speech
    speaker = None
    if args.play:
        from ibot.speech.audio import Speaker

        speaker = Speaker(cfg.output_device)
    ok = True
    mac = MacSynth(cfg)
    if mac.available():
        for text in LINES:
            fresh = f"{text} ({uuid.uuid4().hex[:4]})"
            started = time.monotonic()
            chunks = mac.open(fresh)
            first = time.monotonic() - started
            audio = np.concatenate(list(chunks))
            total = time.monotonic() - started
            print(
                f"Mac voice: first audio {first:.2f}s, {audio.size / mac.rate:.1f}s in {total:.2f}s"
            )
            if speaker is not None:
                speaker.play_blocking(audio, mac.rate)
    else:
        print(f"Mac voice NOT reachable at {cfg.mac_voice_url}")
        ok = False
    if not cfg.tts_model.exists():
        print(f"Kokoro not installed at {cfg.tts_model}; skipped")
        if speaker is not None:
            speaker.close()
        return 0 if ok else 1
    kokoro = KokoroSynth(cfg)
    for text in LINES:
        started = time.monotonic()
        samples, rate = kokoro.synth(f"{text} ({uuid.uuid4().hex[:4]})")
        total = time.monotonic() - started
        seconds = samples.size / rate
        print(f"Kokoro: {seconds:.1f}s in {total:.2f}s (RTF {total / seconds:.2f})")
        if speaker is not None:
            speaker.play_blocking(samples, rate)
    if speaker is not None:
        speaker.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
