from __future__ import annotations

import asyncio
import dataclasses
import logging
import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import FastAPI, Header, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ibot.bus import Bus
from ibot.config import REPO_ROOT, ConfigError
from ibot.messages import (
    AnswerCaptureChanged,
    Listen,
    OperatorAction,
    Phase,
    PhaseChanged,
    ReportReady,
    Say,
    SpeechStarted,
    StopListening,
    UserTurnEnded,
)
from ibot.models import CandidateProfile

if TYPE_CHECKING:
    from ibot.robot import Robot

log = logging.getLogger(__name__)

MAX_RESUME_CHARS = 20_000
ASSETS = Path(__file__).with_name("assets")


class SessionSettings(BaseModel):
    question_count: int | None = Field(None, ge=1, le=12)
    focus: Literal["behavioural", "motivation", "resume", "mixed"] | None = None
    tone: Literal["warm", "neutral", "formal"] | None = None
    followups_per_question: int | None = Field(None, ge=0, le=2)
    warmup: bool | None = None
    candidate_questions: bool | None = None
    role: str | None = Field(None, max_length=120)
    reasoning: bool | None = None
    auto_continue: bool | None = None
    answer_silence_s: float | None = Field(None, ge=0.5, le=15)
    audio_source: Literal["robot", "phone"] | None = None
    strictness: Literal["gentle", "balanced", "tough"] | None = None


class SessionRequest(BaseModel):
    name: str = Field("", max_length=80)
    resume_text: str = Field("", max_length=MAX_RESUME_CHARS)
    settings: SessionSettings = Field(default_factory=SessionSettings)


class EventHub:
    def __init__(self, bus: Bus) -> None:
        self._clients: set[asyncio.Queue[dict[str, Any]]] = set()
        self._said: dict[str, str] = {}
        bus.subscribe(PhaseChanged, lambda m: self._send(type="phase", phase=str(m.new)))
        bus.subscribe(Say, self._on_say)
        bus.subscribe(SpeechStarted, self._on_speech_started)
        bus.subscribe(Listen, lambda m: self._send(type="listening", on=True))
        bus.subscribe(StopListening, lambda m: self._send(type="listening", on=False))
        bus.subscribe(UserTurnEnded, lambda m: self._send(type="answer", text=m.answer.text))
        bus.subscribe(ReportReady, lambda m: self._send(type="report", session_id=m.session_id))
        bus.subscribe(AnswerCaptureChanged, self._on_capture)

    def _on_capture(self, msg: AnswerCaptureChanged) -> None:
        self._send(**_capture_event(msg))

    def _on_say(self, msg: Say) -> None:
        self._said[msg.utterance_id] = msg.text
        while len(self._said) > 32:
            self._said.pop(next(iter(self._said)))

    def _on_speech_started(self, msg: SpeechStarted) -> None:
        text = self._said.pop(msg.utterance_id, None)
        if text is not None:
            self._send(type="robot", text=text)

    def _send(self, **event: Any) -> None:
        for queue in list(self._clients):
            if queue.qsize() < 256:
                queue.put_nowait(event)

    def connect(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._clients.add(queue)
        return queue

    def disconnect(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._clients.discard(queue)


def create_api(robot: Robot) -> FastAPI:
    from ibot.robot import Busy

    app = FastAPI(title="HR-D2", docs_url="/api/docs", openapi_url="/api/openapi.json")
    hub = EventHub(robot.app.bus)
    answer_session = ""
    answer_key = ""

    def owns_answer(session_id: str, key: str) -> bool:
        return (
            answer_session == session_id == robot.status.session_id
            and key.isascii()
            and secrets.compare_digest(key, answer_key)
        )

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        brains = {c.name: await c.available() for c in robot.brain.clients}
        ears = await robot.mac_asr.available() if robot.mac_asr is not None else False
        capture = robot.ears.capture if robot.ears is not None else None
        return {
            "phase": str(robot.status.phase),
            "session_id": robot.status.session_id,
            "brains": brains,
            "mac_ears": ears,
            "site_url": robot.site_url(),
            "answer_silence_s": (
                robot.config.interview.answer_silence_s or robot.config.speech.end_of_turn_s
            ),
            "auto_continue": robot.config.interview.auto_continue,
            "capture": _capture_event(capture) if capture is not None else None,
        }

    @app.post("/api/session", status_code=201)
    async def start(req: SessionRequest) -> dict[str, str]:
        nonlocal answer_session, answer_key
        settings = req.settings.model_dump(exclude_none=True)
        if settings.get("audio_source") == "phone" and robot.ears is None:
            raise HTTPException(409, "Phone microphone is unavailable")
        if settings.get("audio_source") == "robot" and robot.ears is not None and robot.mic is None:
            raise HTTPException(409, "Robot microphone is unavailable. Use the phone microphone.")
        if "role" in settings:
            settings["role"] = " ".join(settings["role"].split())
        profile = CandidateProfile(
            name=" ".join(req.name.split()), resume_text=req.resume_text.strip()
        )
        try:
            session_id = robot.start_session(settings, profile)
        except Busy as e:
            raise HTTPException(409, str(e)) from None
        except ConfigError as e:
            raise HTTPException(422, str(e)) from None
        answer_session, answer_key = session_id, secrets.token_urlsafe(32)
        return {"session_id": session_id, "answer_key": answer_key}

    @app.post("/api/session/{session_id}/answer/{turn_id}/finish", status_code=202)
    async def finish_answer(
        session_id: str, turn_id: int, x_answer_key: str = Header(default="")
    ) -> dict[str, int]:
        if not owns_answer(session_id, x_answer_key):
            raise HTTPException(403, "This device did not start the interview")
        ears = robot.ears
        if (
            ears is None
            or robot.status.phase is not Phase.LISTENING
            or not ears.finish(session_id, turn_id, "robot")
        ):
            raise HTTPException(409, "The robot is no longer recording this answer")
        return {"turn_id": turn_id}

    @app.websocket("/api/session/{session_id}/microphone")
    async def phone_microphone(ws: WebSocket, session_id: str, rate: int, key: str) -> None:
        ears = robot.ears
        if ears is None or not 8000 <= rate <= 96000 or not owns_answer(session_id, key):
            await ws.close(code=1008)
            return
        from ibot.speech.ears import PhoneAudio

        decoder = PhoneAudio(rate)
        await ws.accept()
        try:
            while owns_answer(session_id, key) and robot.status.phase is not Phase.DONE:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                packet = message.get("bytes")
                if packet is None or not 4 <= len(packet) <= 4 + rate // 5 or len(packet) % 2:
                    await ws.close(code=1003)
                    return
                if robot.status.phase is not Phase.LISTENING:
                    continue
                turn_id = int.from_bytes(packet[:4], "little")
                if len(packet) == 4:
                    ears.feed_phone(session_id, turn_id, b"", decoder, last=True)
                    accepted = ears.finish(session_id, turn_id, "phone")
                    await ws.send_json({"turn_id": turn_id, "accepted": accepted})
                else:
                    ears.feed_phone(session_id, turn_id, packet[4:], decoder)
        except WebSocketDisconnect:
            pass

    @app.get("/api/report/{session_id}")
    async def report(session_id: str) -> dict[str, Any]:
        cached = robot.status.reports.get(session_id)
        if cached is not None:
            return {"session_id": session_id, "report": dataclasses.asdict(cached)}
        try:
            data = await asyncio.to_thread(robot.store.load, session_id)
        except (ValueError, FileNotFoundError):
            raise HTTPException(404, "no such report") from None
        return {"session_id": session_id, "report": data["report"]}

    @app.delete("/api/session/{session_id}", status_code=204)
    async def delete(session_id: str) -> Response:
        if session_id == robot.status.session_id and robot.status.phase not in (
            Phase.IDLE,
            Phase.DONE,
        ):
            raise HTTPException(409, "end the interview before deleting it")
        robot.status.reports.pop(session_id, None)
        try:
            found = await asyncio.to_thread(robot.store.delete, session_id)
        except ValueError:
            raise HTTPException(404, "no such session") from None
        if not found:
            raise HTTPException(404, "no such session")
        return Response(status_code=204)

    @app.post("/api/operator/{action}", status_code=202)
    async def operator(action: OperatorAction) -> dict[str, str]:
        robot.operator(action)
        return {"action": action.value}

    @app.websocket("/api/events")
    async def events(ws: WebSocket) -> None:
        await ws.accept()
        queue = hub.connect()
        receiver = asyncio.ensure_future(_drain(ws))
        try:
            await ws.send_json({"type": "phase", "phase": str(robot.status.phase)})
            if robot.ears is not None and (capture := robot.ears.capture) is not None:
                await ws.send_json(_capture_event(capture))
            while not receiver.done():
                getter = asyncio.ensure_future(queue.get())
                await asyncio.wait({getter, receiver}, return_when=asyncio.FIRST_COMPLETED)
                if not getter.done():
                    getter.cancel()
                    break
                await ws.send_json(getter.result())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            receiver.cancel()
            hub.disconnect(queue)

    pdf_dir = REPO_ROOT / "models" / "pdfjs"
    if (pdf_dir / "build" / "pdf.mjs").is_file():
        app.mount("/hrd2-assets/pdfjs", StaticFiles(directory=pdf_dir), name="pdfjs")
    app.mount("/hrd2-assets", StaticFiles(directory=ASSETS), name="intake-assets")
    web_dir = robot.config.robot.web_dir
    if (web_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    else:

        @app.get("/", response_class=FileResponse)
        async def intake() -> FileResponse:
            return FileResponse(ASSETS / "index.html", media_type="text/html")

    return app


def _capture_event(msg: AnswerCaptureChanged) -> dict[str, Any]:
    return {"type": "capture", **dataclasses.asdict(msg)}


async def _drain(ws: WebSocket) -> None:
    try:
        while True:
            await ws.receive_text()
    except (WebSocketDisconnect, RuntimeError):
        return
