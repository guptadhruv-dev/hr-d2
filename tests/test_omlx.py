from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest
from helpers import CONFIG

from ibot.brain.client import BrainError, ChatClient, make_clients
from ibot.config import env, load_config, read_env_file


def _sse(*chunks: dict) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _delta(**delta: str) -> dict:
    return {"choices": [{"index": 0, "delta": delta}]}


@pytest.mark.asyncio
async def test_streaming_keeps_only_content_and_sends_the_key() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = _sse(
            _delta(role="assistant"),
            _delta(reasoning_content="The candidate seems vague, "),
            _delta(reasoning_content="ask for one example."),
            _delta(content='{"reaction": "Okay.'),
            _delta(content='", "followup": ""}'),
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = ChatClient(
        "mac",
        "http://fake/v1",
        "m",
        api_key="k123",
        stream=True,
        transport=httpx.MockTransport(handler),
    )
    reply = await client.complete_json([], max_tokens=50, timeout=1, schema={})
    await client.aclose()
    assert reply == {"reaction": "Okay.", "followup": ""}
    assert seen[0].headers["authorization"] == "Bearer k123"
    assert json.loads(seen[0].content)["stream"] is True


@pytest.mark.asyncio
async def test_reasoning_only_stream_is_an_error_not_speech() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = _sse(_delta(reasoning_content="Thinking out loud about the answer."))
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = ChatClient(
        "mac", "http://fake/v1", "m", stream=True, transport=httpx.MockTransport(handler)
    )
    with pytest.raises(BrainError, match="empty reply"):
        await client.complete([], max_tokens=50, timeout=1)
    await client.aclose()


@pytest.mark.asyncio
async def test_a_rejected_key_says_how_to_fix_it(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    client = ChatClient(
        "mac",
        "http://fake/v1",
        "m",
        api_key="wrong",
        stream=True,
        transport=httpx.MockTransport(handler),
    )
    with caplog.at_level(logging.ERROR):
        assert await client.available() is False
    assert "OMLX_API_KEY" in caplog.text
    with pytest.raises(BrainError, match="OMLX_API_KEY"):
        await client.complete([], max_tokens=4, timeout=1)
    await client.aclose()


@pytest.mark.asyncio
async def test_a_missing_server_says_to_launch_omlx(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = ChatClient("mac", "http://fake/v1", "m", transport=httpx.MockTransport(handler))
    with caplog.at_level(logging.ERROR):
        assert await client.available() is False
    assert "launch the oMLX menu-bar app" in caplog.text
    await client.aclose()
    caplog.clear()
    npu = ChatClient("npu", "http://fake/v1", "m", transport=httpx.MockTransport(handler))
    with caplog.at_level(logging.ERROR):
        assert await npu.available() is False
    assert "no LLM server" in caplog.text and "oMLX" not in caplog.text
    await npu.aclose()


@pytest.mark.asyncio
async def test_every_request_gets_the_long_timeout() -> None:
    timeouts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    client = ChatClient(
        "mac",
        "http://fake/v1",
        "m",
        request_timeout_s=180.0,
        connect_timeout_s=3.0,
        transport=httpx.MockTransport(handler),
    )
    await client.complete([], max_tokens=4, timeout=8)
    await client.aclose()
    assert timeouts[0]["read"] == 180.0
    assert timeouts[0]["connect"] == 3.0


@pytest.mark.asyncio
async def test_no_key_turns_the_mac_brain_off_but_keeps_the_rest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = CONFIG.brain
    with caplog.at_level(logging.ERROR):
        clients = make_clients(cfg, api_key="")
    assert [c.name for c in clients] == (["npu"] if cfg.npu_enabled else [])
    assert "OMLX_API_KEY" in caplog.text
    for client in clients:
        await client.aclose()
    clients = make_clients(cfg, api_key="k")
    assert clients[0].name == "mac"
    assert clients[0].base_url == cfg.mac_url.rstrip("/")
    for client in clients:
        await client.aclose()


def test_env_prefers_the_environment_over_the_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(
        "# local secrets\nexport OMLX_API_KEY='from-file'\nOMLX_MODEL=\"file-model\"\n\nJUNK\n"
    )
    assert read_env_file(tmp_path / ".env") == {
        "OMLX_API_KEY": "from-file",
        "OMLX_MODEL": "file-model",
    }
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    assert env("OMLX_API_KEY", tmp_path) == "from-file"
    monkeypatch.setenv("OMLX_API_KEY", "from-env")
    assert env("OMLX_API_KEY", tmp_path) == "from-env"
    assert env("OMLX_API_KEY", tmp_path / "missing") == "from-env"


def test_omlx_env_overrides_the_toml_url_but_not_the_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OMLX_BASE_URL", "http://192.168.2.1:11435/v1")
    monkeypatch.setenv("OMLX_MODEL", "other-model")
    cfg = load_config()
    assert cfg.brain.mac_url == "http://192.168.2.1:11435/v1"
    assert cfg.brain.mac_model == "other-model"
    cli = load_config(overrides={"brain": {"mac_url": "http://127.0.0.1:11435/v1"}})
    assert cli.brain.mac_url == "http://127.0.0.1:11435/v1"
