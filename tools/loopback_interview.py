from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from ibot.config import load_config
from ibot.models import CandidateProfile
from ibot.runner import run_robot
from ibot.speech import SAMPLE_RATE
from ibot.speech.audio import resample

ROOT = Path(__file__).resolve().parents[1]

ANSWERS = [
    "Sure. I'm a final year computer science student. Um, I've been building a small robot "
    "that helps people practise interviews, and I'm proud of how the speech pipeline turned out.",
    "In my internship last summer our nightly data export kept failing and nobody owned it. "
    "I read through the logs, found that two jobs were writing the same file, and I added a lock "
    "and a retry. After that the export ran every night for three months without a single failure, "
    "and my manager asked me to document it for the whole team.",
    "I worked with my team on a group project once.",
    "Uh, so the outcome was that we finished on time, and I learned to split work earlier.",
    "Last semester two people in my project group disagreed about the database. I set up a short "
    "call, asked each of them to list what they needed, and we picked Postgres because it covered "
    "both lists. We shipped two weeks early.",
    "I had to learn React in one week for a hackathon. I built tiny practice apps every evening "
    "and by the weekend I wrote most of our front end. We placed second out of forty teams.",
    "What does a typical first month look like for an intern on your team?",
]

BLOCK = 512
RATE = SAMPLE_RATE


class ScriptedMicrophone:
    def __init__(self, answers: list[np.ndarray], lead_s: float = 1.2) -> None:
        self.frames: queue.Queue[np.ndarray] = queue.Queue(maxsize=2000)
        self._answers = list(answers)
        self._lead = lead_s
        self._pending: queue.Queue[np.ndarray] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="scripted-mic", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def flush(self) -> None:
        while not self.frames.empty():
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break
        if self._answers:
            audio = self._answers.pop(0)
            silence = np.zeros(int(self._lead * RATE), np.float32)
            self._pending.put(np.concatenate([silence, audio]))

    def _run(self) -> None:
        noise = np.random.default_rng(0)
        current = np.zeros(0, np.float32)
        pos = 0
        deadline = time.monotonic()
        while not self._stop.is_set():
            if pos >= current.size:
                try:
                    current, pos = self._pending.get_nowait(), 0
                except queue.Empty:
                    current, pos = np.zeros(0, np.float32), 0
            block = current[pos : pos + BLOCK]
            pos += block.size
            if block.size < BLOCK:
                block = np.concatenate([block, np.zeros(BLOCK - block.size, np.float32)])
            block = block + noise.normal(0, 0.002, BLOCK).astype(np.float32)
            with contextlib.suppress(queue.Full):
                self.frames.put_nowait(block)
            deadline += BLOCK / RATE
            time.sleep(max(0.0, deadline - time.monotonic()))


def synth_answers(voice: str) -> list[np.ndarray]:
    from kokoro_onnx import Kokoro

    cfg = load_config().speech
    kokoro = Kokoro(str(cfg.tts_model), str(cfg.tts_voices))
    out = []
    for text in ANSWERS:
        samples, rate = kokoro.create(text, voice=voice, speed=1.0, lang="en-us")
        out.append(resample(np.asarray(samples, np.float32), rate, RATE))
    return out


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=3) as r:
        return json.loads(r.read())


def _ps(pids: dict[str, int]) -> str:
    parts = []
    for name, pid in pids.items():
        out = subprocess.run(
            ["ps", "-o", "rss=,pcpu=", "-p", str(pid)], capture_output=True, text=True
        )
        if out.stdout.strip():
            rss, cpu = out.stdout.split()
            parts.append(f"{name} {int(rss) / 1024:.0f} MB {float(cpu):.0f}%")
    return " | ".join(parts)


def _pid(pattern: str) -> int | None:
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def watch(port: int, log_path: Path, timeout_s: float, result: dict) -> None:
    try:
        result["ok"] = _watch(port, log_path, timeout_s)
    except Exception as e:
        result["error"] = repr(e)
    finally:
        os.kill(os.getpid(), signal.SIGTERM)


def _watch(port: int, log_path: Path, timeout_s: float) -> bool:
    pids = {"ibot": os.getpid()}
    for name, pattern in (("hrd2-ears", "hrd2-ears"), ("lmstudio", "LM Studio Helper")):
        pid = _pid(pattern)
        if pid:
            pids[name] = pid
    started = time.monotonic()
    peak = 0.0
    with log_path.open("a") as log:
        while time.monotonic() - started < timeout_s:
            time.sleep(2)
            try:
                status = _get(f"http://127.0.0.1:{port}/api/status")
            except OSError:
                continue
            usage = _ps(pids)
            rss = float(usage.split(" MB")[0].split()[-1]) if usage else 0.0
            peak = max(peak, rss)
            log.write(f"{time.monotonic() - started:6.1f}s {status['phase']:<13} {usage}\n")
            log.flush()
            if status["phase"] == "done" and status["session_id"]:
                time.sleep(4)
                report = _get(f"http://127.0.0.1:{port}/api/report/{status['session_id']}")
                (log_path.parent / "loopback-report.json").write_text(json.dumps(report, indent=2))
                log.write(f"peak ibot RSS {peak:.0f} MB\n")
                return True
        log.write("timed out before the interview finished\n")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Full interview with synthesized spoken answers")
    parser.add_argument("--voice", default="am_michael")
    parser.add_argument("--questions", type=int, default=3)
    parser.add_argument("--mac-local", action="store_true")
    parser.add_argument("--no-face", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "loopback")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=args.out / "loopback.log",
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)-5s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    print("synthesizing candidate answers…", flush=True)
    answers = synth_answers(args.voice)
    overrides: dict = {"robot": {"fullscreen": False, "body": "sim"}}
    if args.no_face:
        overrides["robot"]["face"] = "none"
    if args.mac_local:
        overrides["brain"] = {"mac_url": "http://127.0.0.1:11435/v1"}
        overrides["asr"] = {"mac_url": "http://127.0.0.1:8090"}
        overrides["speech"] = {"mac_voice_url": "http://127.0.0.1:8091"}
    config = load_config(overrides=overrides)
    usage = args.out / "usage.log"
    usage.write_text("")
    result: dict = {}
    threading.Thread(
        target=watch, args=(config.robot.api_port, usage, args.timeout, result), daemon=True
    ).start()
    resume = args.resume.read_text(encoding="utf-8") if args.resume else ""
    print(f"running; logs in {args.out}", flush=True)
    code = run_robot(
        config,
        auto_start=True,
        settings={"question_count": args.questions, "role": "software engineering intern"},
        profile=CandidateProfile(name="Sam", resume_text=resume),
        microphone=ScriptedMicrophone(answers),
    )
    print((args.out / "usage.log").read_text())
    if not result.get("ok"):
        print(f"loopback FAILED: {result.get('error', 'interview did not finish')}")
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
