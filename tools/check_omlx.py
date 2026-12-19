from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import sys
import time
from dataclasses import dataclass
from typing import Any

import httpx

from ibot.brain.client import make_clients, parse_json
from ibot.brain.prompts import FOLLOWUP_SCHEMA, followup_messages
from ibot.config import env, load_config

Q1 = "Tell me about a time you had to solve a difficult problem."
A1 = (
    "In my internship our nightly export job kept failing. I read the logs and saw it broke "
    "when two jobs wrote the same temp file, so I added a file lock and a retry, and it has "
    "not failed since."
)
Q2 = "Why do you want to work as a drone pilot?"
A2 = (
    "I have flown survey drones for two summers for a farm co-op, and I like that the job "
    "mixes careful planning with being outside. I want to get my commercial licence next."
)


class Fail(Exception):
    pass


@dataclass
class Reply:
    content: str
    reasoning: str
    ttft: float
    total: float


async def stream_chat(
    http: httpx.AsyncClient, model: str, messages: list[dict[str, str]], *, reasoning: bool
) -> Reply:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": 1200 if reasoning else 200,
        "stream": True,
        "reasoning_effort": "low" if reasoning else "off",
        "temperature": 1.0 if reasoning else 0.7,
        "top_p": 0.95 if reasoning else 0.8,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": FOLLOWUP_SCHEMA},
        },
    }
    content: list[str] = []
    thought: list[str] = []
    first = 0.0
    started = time.monotonic()
    async with http.stream("POST", "/chat/completions", json=body) as response:
        if response.status_code == 401:
            raise Fail("oMLX rejected the API key (HTTP 401); set OMLX_API_KEY in .env")
        if response.status_code >= 400:
            await response.aread()
            raise Fail(f"chat failed with HTTP {response.status_code}: {response.text[:300]}")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise Fail(f"server error: {chunk['error']}")
            for choice in chunk.get("choices") or ():
                delta = choice.get("delta") or {}
                text = delta.get("content") or ""
                think = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (text or think) and not first:
                    first = time.monotonic() - started
                content.append(text)
                thought.append(think)
    return Reply("".join(content).strip(), "".join(thought), first, time.monotonic() - started)


def turn_messages(
    history: tuple[tuple[str, str], ...], question: str, answer: str, name: str
) -> list[dict[str, str]]:
    return followup_messages(
        question, question, answer, "a drone pilot role", "warm", True, history=history, name=name
    )


def show(label: str, reply: Reply) -> None:
    words = len(reply.reasoning.split())
    print(
        f"  {label:<22} first token {reply.ttft:5.2f}s  total {reply.total:5.2f}s  "
        f"thinking {words:3d} words  → {' '.join(reply.content.split())[:70]}"
    )


async def run(base_url: str, model: str, key: str, fast_s: float) -> None:
    headers = {"Authorization": f"Bearer {key}"}
    timeout = httpx.Timeout(180.0, connect=3.0)
    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=timeout) as http:
        try:
            response = await http.get("/models", timeout=5.0)
        except httpx.ConnectError as e:
            raise Fail(
                f"no oMLX server at {base_url}; launch the oMLX menu-bar app on the Mac "
                "(server on 0.0.0.0:11435)"
            ) from e
        if response.status_code == 401:
            raise Fail("oMLX rejected the API key (HTTP 401); set OMLX_API_KEY in .env")
        response.raise_for_status()
        ids = [m.get("id") for m in response.json().get("data", [])]
        if model not in ids:
            raise Fail(f"{model} is not offered by oMLX (has {ids})")
        print(f"models: {model} is offered")
        started = time.monotonic()
        await stream_chat(http, model, [{"role": "user", "content": "Say OK."}], reasoning=False)
        print(f"warm-up: {time.monotonic() - started:.2f}s (includes loading the model if idle)")

        name = f"Sam{secrets.randbelow(10_000)}"
        first = turn_messages((), Q1, A1, name)
        second = turn_messages(((Q1, A1),), Q2, A2, name)
        if first[0] != second[0]:
            raise Fail("the system prompt changed between turns, so the prefix cache cannot work")
        print(f"system prompt: identical across turns ({len(first[0]['content'])} characters)")

        print("reasoning off:")
        replies = []
        for label, messages in (("turn 1", first), ("turn 2", second)):
            reply = await stream_chat(http, model, messages, reasoning=False)
            show(label, reply)
            if reply.reasoning.strip():
                raise Fail("reasoning came back with reasoning_effort off")
            parse_json(reply.content)
            replies.append(reply)
        if replies[1].ttft > fast_s:
            raise Fail(
                f"turn 2 took {replies[1].ttft:.2f}s to the first token (limit {fast_s:.1f}s); "
                "the prefix cache did not help"
            )

        print("reasoning low:")
        reply = await stream_chat(http, model, second, reasoning=True)
        show("turn 2 (low)", reply)
        if not reply.reasoning.strip():
            raise Fail("no reasoning came back with reasoning_effort low")
        parse_json(reply.content)

    print("app client:")
    clients = make_clients(load_config(overrides={"brain": {"mac_url": base_url}}).brain, key)
    try:
        mac = next(c for c in clients if c.name == "mac")
        started = time.monotonic()
        data = await mac.complete_json(second, max_tokens=200, timeout=30, schema=FOLLOWUP_SCHEMA)
        print(f"  {'ChatClient (stream)':<22} total {time.monotonic() - started:5.2f}s  → {data}")
    finally:
        for client in clients:
            await client.aclose()


def main() -> int:
    config = load_config().brain
    parser = argparse.ArgumentParser(description="Check the oMLX server the robot's brain uses")
    parser.add_argument("--base-url", default=config.mac_url)
    parser.add_argument("--model", default=config.mac_model)
    parser.add_argument("--fast-s", type=float, default=1.0)
    args = parser.parse_args()
    key = env("OMLX_API_KEY")
    if not key:
        print("failed: OMLX_API_KEY is not set; copy .env.example to .env and fill it in")
        return 1
    print(f"oMLX at {args.base_url}, model {args.model}")
    try:
        asyncio.run(run(args.base_url.rstrip("/"), args.model, key, args.fast_s))
    except Fail as e:
        print(f"failed: {e}")
        return 1
    except (httpx.HTTPError, ValueError, RuntimeError) as e:
        print(f"failed: {type(e).__name__}: {e}")
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
