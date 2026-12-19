from __future__ import annotations

import argparse
import asyncio
import sys
import time

from ibot.brain.client import ChatClient, make_clients
from ibot.brain.prompts import (
    FOLLOWUP_SCHEMA,
    LABEL_SCHEMA,
    followup_messages,
    label_messages,
)
from ibot.config import load_config

QUESTION = "Tell me about a time you had to solve a difficult problem."
ANSWER = (
    "So in my internship last summer we had this nightly export job that kept failing and "
    "honestly nobody really owned it. Um, I started looking at the logs every morning and I "
    "noticed the failures always happened when two jobs ran at the same time, they were both "
    "writing to the same temporary file. I talked to my mentor about it and then I added a file "
    "lock and a retry with backoff, and I wrote a small test that ran both jobs together. "
) * 3


async def check(client: ChatClient, runs: int) -> bool:
    print(f"\n[{client.name}] {client.model}")
    if not await client.available():
        print("  not reachable")
        return False
    for i in range(runs):
        started = time.monotonic()
        if client.writes_speech:
            data = await client.complete_json(
                followup_messages(
                    QUESTION, QUESTION, ANSWER, "software engineering intern", "warm", True
                ),
                max_tokens=160,
                timeout=30,
                schema=FOLLOWUP_SCHEMA,
            )
        else:
            data = await client.complete_json(
                label_messages(QUESTION, ANSWER), max_tokens=16, timeout=60, schema=LABEL_SCHEMA
            )
        print(f"  run {i + 1}: {time.monotonic() - started:.2f}s → {data}")
    return True


async def main() -> int:
    parser = argparse.ArgumentParser(description="Time a follow-up decision on each brain")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--mac-local", action="store_true")
    args = parser.parse_args()
    overrides = {"brain": {"mac_url": "http://127.0.0.1:11435/v1"}} if args.mac_local else {}
    clients = make_clients(load_config(overrides=overrides).brain)
    print(f"answer ≈ {len(ANSWER.split())} words")
    ok = []
    for client in clients:
        try:
            ok.append(await check(client, args.runs))
        except Exception as e:
            print(f"  failed: {e}")
            ok.append(False)
        finally:
            await client.aclose()
    return 0 if any(ok) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
