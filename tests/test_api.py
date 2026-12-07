from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ibot.api.server import create_api
from ibot.config import load_config
from ibot.messages import AnswerCaptureChanged, Phase
from ibot.robot import Robot


async def _wait_phase(client: httpx.AsyncClient, phase: str, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if (await client.get("/api/status")).json()["phase"] == phase:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"phase never became {phase}")


@pytest.mark.asyncio
async def test_session_lifecycle_over_http(tmp_path: Path, monkeypatch) -> None:
    read_end, _ = os.pipe()
    monkeypatch.setattr("sys.stdin", os.fdopen(read_end))
    config = load_config(
        overrides={
            "paths": {"data_dir": str(tmp_path)},
            "brain": {"mac_enabled": False, "npu_enabled": False},
            "asr": {"mac_enabled": False, "local_model_dir": str(tmp_path / "none")},
            "robot": {
                "voice": "console",
                "ears": "console",
                "face": "none",
                "body": "none",
                "brain": "rules",
                "api_enabled": False,
                "web_dir": str(tmp_path / "web"),
            },
        }
    )
    robot = Robot(config)
    await robot.start()
    transport = httpx.ASGITransport(app=create_api(robot))
    async with httpx.AsyncClient(transport=transport, base_url="http://robot") as client:
        assert (await client.get("/")).status_code == 200
        status = (await client.get("/api/status")).json()
        assert status["phase"] == "idle" and status["brains"] == {}

        bad = await client.post("/api/session", json={"settings": {"question_count": 99}})
        assert bad.status_code == 422
        harsh = await client.post("/api/session", json={"settings": {"strictness": "brutal"}})
        assert harsh.status_code == 422

        started = await client.post(
            "/api/session",
            json={
                "name": "Sam",
                "settings": {
                    "question_count": 1,
                    "role": "  data   analyst ",
                    "reasoning": True,
                    "strictness": "tough",
                },
            },
        )
        assert started.status_code == 201
        session_id = started.json()["session_id"]
        await _wait_phase(client, "listening")
        assert (await client.post("/api/session", json={})).status_code == 409
        assert (await client.delete(f"/api/session/{session_id}")).status_code == 409

        assert (await client.post("/api/operator/end")).status_code == 202
        assert (await client.post("/api/operator/bogus")).status_code == 422
        await _wait_phase(client, "done")

        report = await client.get(f"/api/report/{session_id}")
        assert report.status_code == 200
        assert report.json()["report"]["session_id"] == session_id
        assert (await client.get("/api/report/../etc")).status_code == 404

        assert (await client.delete(f"/api/session/{session_id}")).status_code == 204
        assert (await client.get(f"/api/report/{session_id}")).status_code == 404
        assert (await client.delete(f"/api/session/{session_id}")).status_code == 404
    await robot.close()


@pytest.mark.asyncio
async def test_answer_controls_and_assets_use_the_web_session(tmp_path: Path) -> None:
    sid = "web-session"
    turn_id = 12
    frames = []
    finishes = []
    status = SimpleNamespace(session_id="", phase=Phase.IDLE)

    def start(settings, profile):
        assert settings == {"auto_continue": False, "audio_source": "phone"}
        status.session_id = sid
        status.phase = Phase.LISTENING
        return sid

    def finish(session_id, turn, source):
        finishes.append((session_id, turn, source))
        return turn == turn_id and robot.ears.capture.audio_source == source

    robot = SimpleNamespace(
        config=load_config(overrides={"robot": {"web_dir": str(tmp_path / "no-custom-site")}}),
        app=SimpleNamespace(bus=SimpleNamespace(subscribe=lambda *args: None)),
        status=status,
        ears=SimpleNamespace(
            capture=AnswerCaptureChanged(sid, turn_id, True, "phone", False),
            finish=finish,
            feed_phone=lambda *args, **kwargs: frames.append((args, kwargs)),
        ),
        mic=None,
        start_session=start,
    )
    app = create_api(robot)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://robot") as client:
        html = (await client.get("/")).text
        for control in ("auto-continue", "silence", "select-mic", "import-pdf", "resume"):
            assert f'id="{control}"' in html
        assert (await client.get("/hrd2-assets/intake.js")).status_code == 200

        response = await client.post(
            "/api/session", json={"settings": {"auto_continue": False, "audio_source": "phone"}}
        )
        assert response.status_code == 201
        key = response.json()["answer_key"]
        target = f"/api/session/{sid}/answer/{turn_id}/finish"
        assert (await client.post(target)).status_code == 403
        assert finishes == []

        packet = turn_id.to_bytes(4, "little")
        incoming = iter(
            [
                {"type": "websocket.connect"},
                {"type": "websocket.receive", "bytes": packet + b"\x01\x02"},
                {"type": "websocket.receive", "bytes": packet},
                {"type": "websocket.disconnect", "code": 1000},
            ]
        )
        outgoing = []

        async def receive():
            return next(incoming)

        async def send(message):
            outgoing.append(message)

        await app(
            {
                "type": "websocket",
                "path": f"/api/session/{sid}/microphone",
                "query_string": f"rate=48000&key={key}".encode(),
                "headers": [],
            },
            receive,
            send,
        )
        assert outgoing[0]["type"] == "websocket.accept"
        assert json.loads(outgoing[1]["text"]) == {"turn_id": turn_id, "accepted": True}
        assert frames[0][0][:3] == (sid, turn_id, b"\x01\x02")
        assert frames[1][1] == {"last": True}
        assert finishes == [(sid, turn_id, "phone")]

        robot.ears.capture = AnswerCaptureChanged(sid, turn_id, True, "robot", False)
        assert (await client.post(target, headers={"X-Answer-Key": key})).status_code == 202
        assert finishes[-1] == (sid, turn_id, "robot")
