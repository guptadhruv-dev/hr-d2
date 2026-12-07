from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import queue
import threading
import time
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

log = logging.getLogger("hrd2-voice")

HERE = Path(__file__).resolve().parent
_END = object()


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Engine:
    def __init__(self, args: argparse.Namespace) -> None:
        from mlx_audio.tts.utils import load_model

        self.name = args.model
        self.voice = args.speaker or args.ref_audio.stem
        self._args = args
        self._jobs: queue.Queue = queue.Queue()
        self._model = None
        self._load = load_model
        self.ready = threading.Event()
        self.sample_rate = 24000
        threading.Thread(target=self._run, name="mlx", daemon=True).start()

    def _run(self) -> None:
        started = time.monotonic()
        self._model = self._load(self.name)
        self.sample_rate = int(getattr(self._model, "sample_rate", 24000))
        for _ in self._generate("Hello there.", threading.Event()):
            pass
        log.info("%s ready in %.1fs", self.name, time.monotonic() - started)
        self.ready.set()
        while True:
            text, out, cancelled = self._jobs.get()
            try:
                for chunk in self._generate(text, cancelled):
                    out(chunk)
            except Exception as e:
                log.exception("generation failed")
                out(e)
            out(_END)

    def _generate(self, text: str, cancelled: threading.Event):
        a = self._args
        if a.speaker:
            method = self._model.generate_custom_voice
            kwargs = {"speaker": a.speaker, "language": "English", "instruct": a.instruct}
        else:
            method = self._model.generate
            kwargs = {
                "ref_audio": str(a.ref_audio),
                "ref_text": a.ref_audio.with_suffix(".txt").read_text().strip(),
            }
        accepted = inspect.signature(method).parameters
        kwargs = {k: v for k, v in kwargs.items() if k in accepted and v}
        for result in method(text=text, stream=True, streaming_interval=a.interval, **kwargs):
            if cancelled.is_set():
                return
            yield np.asarray(result.audio, dtype=np.float32).reshape(-1)

    def submit(self, text: str, out, cancelled: threading.Event) -> None:
        self._jobs.put((text, out, cancelled))


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="hrd2-voice")

    @app.get("/health")
    async def health() -> dict:
        if not engine.ready.is_set():
            raise HTTPException(503, "loading")
        return {
            "status": "ok",
            "model": engine.name,
            "voice": engine.voice,
            "sample_rate": engine.sample_rate,
        }

    @app.post("/v1/speak")
    async def speak(req: SpeakRequest) -> StreamingResponse:
        if not engine.ready.is_set():
            raise HTTPException(503, "loading")
        loop = asyncio.get_running_loop()
        chunks: asyncio.Queue = asyncio.Queue()
        cancelled = threading.Event()
        engine.submit(
            req.text, lambda item: loop.call_soon_threadsafe(chunks.put_nowait, item), cancelled
        )
        received = time.monotonic()

        async def body():
            first = None
            seconds = 0.0
            try:
                while True:
                    item = await chunks.get()
                    if item is _END:
                        break
                    if isinstance(item, Exception):
                        raise item
                    if first is None:
                        first = time.monotonic() - received
                    seconds += item.size / engine.sample_rate
                    yield (np.clip(item, -1.0, 1.0) * 32767).astype("<i2").tobytes()
            finally:
                cancelled.set()
                log.info(
                    "%.1fs of audio, first chunk %.2fs, total %.2fs: %s",
                    seconds,
                    first or 0.0,
                    time.monotonic() - received,
                    req.text[:80],
                )

        return StreamingResponse(
            body(),
            media_type="audio/L16",
            headers={"X-Sample-Rate": str(engine.sample_rate)},
        )

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="HR-D2 voice server (MLX TTS)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--model", default="mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16")
    p.add_argument("--ref-audio", type=Path, default=HERE / "ref" / "af_heart.wav")
    p.add_argument("--speaker", default="Aiden")
    p.add_argument(
        "--instruct",
        default="Calm, formal, professional interviewer; polite but firm, measured pace.",
    )
    p.add_argument("--interval", type=float, default=0.64)
    args = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    engine = Engine(args)
    uvicorn.run(create_app(engine), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
