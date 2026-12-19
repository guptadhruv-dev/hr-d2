from __future__ import annotations

import json
import random

import httpx
import numpy as np
import pytest
from helpers import settings

from ibot.brain.client import Brain, ChatClient
from ibot.brain.policy import LlmFollowUps, salvage_followup, without_loops
from ibot.brain.prompts import followup_messages
from ibot.messages import DecideFollowUp
from ibot.models import Answer, Question
from ibot.speech.voice import open_line, speech_pieces

EXPLANATION = (
    "Sure. When two keys hash to the same bucket, the hash map needs a strategy to store both "
    "entries without losing either. The most common approach is chaining, where each bucket "
    "holds a linked list or small array of entries, so collisions just append. Another is open "
    "addressing, where the map probes for the next free slot using a sequence like linear "
    "probing or quadratic probing. Chaining keeps things simple but uses extra memory for "
    "pointers. Open addressing is cache friendly but degrades as the table fills up, which is "
    "why most implementations resize when the load factor crosses about three quarters. Okay, "
    "back to the substring question."
)


def _reply(**changes: object) -> dict:
    base = {
        "relisten": False,
        "label": "too_short",
        "reaction": "",
        "followup": "",
        "mood": "neutral",
        "action": "continue",
        "focus": "",
        "focus_kind": "behavioural",
        "next_question": "",
    }
    return {**base, **changes}


@pytest.mark.asyncio
async def test_a_long_explanation_on_request_is_spoken_in_full() -> None:
    reply = _reply(relisten=True, reaction=EXPLANATION)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        content = json.dumps(reply)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = ChatClient("mac", "http://fake/v1", "m", transport=httpx.MockTransport(handler))
    policy = LlmFollowUps(Brain([client]), None, random.Random(1), timeout_s=5)
    question = Question("ai2", "How would you find the longest substring?", "DSA", scored=False)
    req = DecideFollowUp(
        1,
        question,
        question.text,
        Answer("Before I answer, tell me why my last answer was wrong.", 1.0, 6.0),
        True,
        settings(),
        ack="Mm-hm.",
        focus="DSA",
        focus_kind="technical",
        allow_switch=True,
    )
    try:
        decided = await policy.decide(req)
    finally:
        await client.aclose()
    assert decided.relisten
    assert decided.reaction == EXPLANATION.removeprefix("Sure. ")


def test_long_replies_have_no_word_limit_but_loops_are_stopped() -> None:
    long = " ".join(f"Step {i} puts key {i * 7} in bucket {i % 13} first." for i in range(400))
    assert len(long.split()) > 3000
    assert without_loops(long) == long
    assert without_loops(EXPLANATION) == EXPLANATION
    looping = "Chaining stores both entries. " + "and then it moves on to the next free slot " * 50
    assert without_loops(looping) == "Chaining stores both entries."
    repeated = "Chaining keeps a small list in every bucket. " * 5 + "Okay, back to it."
    assert without_loops(repeated) == "Chaining keeps a small list in every bucket."


def _cut(reply: dict, keep: int) -> str:
    return json.dumps(reply)[:keep]


def test_a_cut_off_reply_keeps_the_sentences_that_arrived() -> None:
    reply = _reply(relisten=True, reaction=EXPLANATION)
    text = json.dumps(reply)
    cut = text[: text.index("Chaining keeps") + 20]
    data = salvage_followup(cut)
    assert data is not None
    assert data["relisten"] is True and data["label"] == "too_short"
    assert data["reaction"].endswith("probing or quadratic probing.")
    assert EXPLANATION.startswith(data["reaction"])
    assert salvage_followup('{"relisten": true, "label": "good", "reaction": "Half a sen') is None
    assert salvage_followup("not json at all") is None


@pytest.mark.asyncio
async def test_policy_speaks_a_reply_that_hit_the_token_limit() -> None:
    text = json.dumps(_reply(relisten=True, reaction=EXPLANATION))
    cut = text[: text.index("Open addressing is") + 10]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": cut}}]})

    client = ChatClient("mac", "http://fake/v1", "m", transport=httpx.MockTransport(handler))
    policy = LlmFollowUps(Brain([client]), None, random.Random(1), timeout_s=5)
    question = Question("q", "Tell me about a challenge.", "challenge")
    req = DecideFollowUp(
        1, question, question.text, Answer("Why was I wrong?", 1.0, 3.0), True, settings()
    )
    try:
        decided = await policy.decide(req)
    finally:
        await client.aclose()
    assert decided.relisten
    assert decided.reaction.endswith("uses extra memory for pointers.")


def test_prompt_invites_feedback_on_request() -> None:
    system = followup_messages("Q", "Q", "a", "", "warm", True)[0]["content"]
    assert "Never refuse" in system
    assert "why an earlier answer was wrong" in system
    assert "at most 70 words" not in system and "never more than 20" not in system


def test_long_text_is_spoken_in_sentence_pieces() -> None:
    text = " ".join([EXPLANATION] * 3)
    pieces = speech_pieces(text)
    assert len(pieces) > 1
    assert all(len(p) <= 400 for p in pieces)
    assert " ".join(pieces).split() == text.split()
    run_on = ", ".join(["and then the pointer moves right"] * 30) + "."
    assert all(len(p) <= 400 for p in speech_pieces(run_on))
    assert " ".join(speech_pieces(run_on)).split() == run_on.split()
    assert speech_pieces("Okay.") == ["Okay."]


def test_pieces_play_back_to_back() -> None:
    spoken: list[str] = []

    class Synth:
        def synth(self, text: str):
            spoken.append(text)
            return np.ones(len(text), dtype=np.float32), 24000

    text = " ".join([EXPLANATION] * 3)
    chunks, rate = open_line(text, Synth(), None)
    assert len(spoken) == 1
    total = sum(chunk.size for chunk in chunks)
    assert rate == 24000
    assert spoken == speech_pieces(text)
    assert total == sum(len(p) for p in spoken)


@pytest.mark.asyncio
async def test_keep_warm_only_after_a_quiet_spell() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}}]})

    client = ChatClient(
        "mac", "http://fake/v1", "m", keep_warm_s=420, transport=httpx.MockTransport(handler)
    )
    await client.keep_warm()
    assert bodies == []
    client._last_used -= 421
    await client.keep_warm()
    await client.keep_warm()
    await client.aclose()
    assert len(bodies) == 1 and bodies[0]["max_tokens"] == 1
    assert client.talking is None
