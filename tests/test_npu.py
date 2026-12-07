from __future__ import annotations

import asyncio
import threading
import time

import httpx
import pytest

from ibot.npu.server import create_app, flatten


def test_flatten_puts_system_before_user_turns() -> None:
    prompt = flatten(
        [
            {"role": "system", "content": "Label the answer."},
            {"role": "user", "content": [{"type": "text", "text": "My answer."}]},
        ]
    )
    assert prompt == "Label the answer.\n\nMy answer."


@pytest.mark.asyncio
async def test_busy_and_timeout_are_reported_and_aborted() -> None:
    stop = threading.Event()
    aborted = []

    def generate(prompt: str, *, max_new_tokens: int, temperature: float):
        stop.wait(5)
        return '{"label": "good"}', {}

    def abort() -> None:
        aborted.append(time.monotonic())
        stop.set()

    app = create_app("m", generate, abort, max_seconds=0.3)
    body = {"messages": [{"role": "user", "content": "hi"}]}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://npu") as client:
        first = asyncio.create_task(client.post("/v1/chat/completions", json=body))
        await asyncio.sleep(0.1)
        second = await client.post("/v1/chat/completions", json=body)
        assert second.status_code == 503
        assert (await first).status_code == 504
        assert aborted
        stop.clear()
        stop.set()
        ok = await client.post("/v1/chat/completions", json=body)
        assert ok.status_code == 200
        assert ok.json()["choices"][0]["message"]["content"] == '{"label": "good"}'
