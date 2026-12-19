from __future__ import annotations

import json

import httpx
import pytest
from helpers import CONFIG

from ibot.brain.client import Brain, ChatClient
from ibot.brain.policy import LlmTailor, clean_followup, clean_tailored, split_reaction
from ibot.models import CandidateProfile


def _client(reply: dict, *, writes_speech: bool = True) -> ChatClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        content = json.dumps(reply)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return ChatClient(
        "fake",
        "http://fake/v1",
        "m",
        writes_speech=writes_speech,
        transport=httpx.MockTransport(handler),
    )


def test_clean_tailored_accepts_questions_and_prompts() -> None:
    assert clean_tailored("Tell me about your Northwind internship.") == (
        "Tell me about your Northwind internship."
    )
    assert clean_tailored('  "What did   you build?" ') == "What did you build?"
    assert clean_tailored("Internship") == ""
    assert clean_tailored("Tell me about it") == ""


def test_clean_followup_keeps_first_question() -> None:
    assert clean_followup("What happened next? And then?") == "What happened next?"
    assert clean_followup("No question here.") == ""
    assert clean_followup("What did you build, and how did you test it?") == "What did you build?"
    assert clean_followup("Which part was yours and why?") == "Which part was yours and why?"


def test_reaction_drops_requests_as_well_as_questions() -> None:
    assert split_reaction("That's still vague. Give me one concrete example.") == (
        "That's still vague.",
        "",
    )
    assert split_reaction("No result there. So, walk me through it. What changed?") == (
        "No result there.",
        "What changed?",
    )
    assert split_reaction("I need more detail than that.")[0] == ""
    assert split_reaction("Clear enough. Tell-tale signs matter.")[0].startswith("Clear enough.")


@pytest.mark.asyncio
async def test_tailor_keeps_imperative_prompts() -> None:
    reply = {
        "questions": [
            "Tell me about a time you reduced export failures at Northwind.",
            "Describe how you built the speech pipeline for InterviewBot?",
            "Bad",
        ]
    }
    tailor = LlmTailor(Brain([_client(reply)]), timeout_s=5)
    out = await tailor.questions(CONFIG.interview, CandidateProfile(resume_text="Northwind intern"))
    assert len(out) == 2


@pytest.mark.asyncio
async def test_tailor_skips_label_only_brain_and_empty_resume() -> None:
    reply = {"questions": ["Tell me about a project you led last year."]}
    npu = LlmTailor(Brain([_client(reply, writes_speech=False)]), timeout_s=5)
    assert await npu.questions(CONFIG.interview, CandidateProfile(resume_text="x")) == ()
    mac = LlmTailor(Brain([_client(reply)]), timeout_s=5)
    assert await mac.questions(CONFIG.interview, CandidateProfile()) == ()


@pytest.mark.asyncio
async def test_reasoning_switch_sets_effort_and_token_budget() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})

    client = ChatClient(
        "mac",
        "http://fake/v1",
        "m",
        reasoning_effort="off",
        reasoning_on_effort="low",
        reasoning_extra_tokens=1000,
        temperature=0.7,
        top_p=0.8,
        reasoning_temperature=1.0,
        reasoning_top_p=0.95,
        transport=httpx.MockTransport(handler),
    )
    await client.complete_json([], max_tokens=100, timeout=1, schema={})
    await client.complete_json([], max_tokens=100, timeout=1, schema={}, reasoning=True)
    await client.aclose()
    assert [b["reasoning_effort"] for b in bodies] == ["off", "low"]
    assert [b["max_tokens"] for b in bodies] == [100, 1100]
    assert [(b["temperature"], b["top_p"]) for b in bodies] == [(0.7, 0.8), (1.0, 0.95)]


@pytest.mark.asyncio
async def test_talking_tracks_real_replies_and_rejections() -> None:
    from ibot.brain.client import BrainError

    accept = {"ok": False}
    seen: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if not accept["ok"]:
            return httpx.Response(400, json={"error": {"message": "Invalid 'reasoning_effort'"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    client = ChatClient("mac", "http://fake/v1", "m", transport=httpx.MockTransport(handler))
    client.on_result = seen.append
    assert client.talking is None
    with pytest.raises(BrainError, match="reasoning_effort"):
        await client.complete([], max_tokens=4, timeout=1)
    assert client.talking is False
    assert await client.verify() is False
    accept["ok"] = True
    assert await client.verify() is True
    await client.aclose()
    assert seen == [False, False, True]


def test_strictness_changes_how_hard_the_prompt_judges() -> None:
    from ibot.brain.prompts import followup_messages

    def system(level: str) -> str:
        return followup_messages("Q?", "Q?", "A", "", "warm", True, strictness=level)[0]["content"]

    gentle, balanced, tough = system("gentle"), system("balanced"), system("tough")
    assert len({gentle, balanced, tough}) == 3
    assert "press on it" in tough and "press on it" not in balanced
    assert "kind, specific suggestion" in gentle
    assert "{" not in tough.replace('{"label"', "")


def _decide(reply: dict, *, allow: bool, kind: str = "main"):
    import asyncio
    import random

    from helpers import settings

    from ibot.brain.policy import LlmFollowUps
    from ibot.messages import DecideFollowUp
    from ibot.models import Answer, Question, QuestionKind

    question = Question("q1", "Tell me about a project.", "", QuestionKind(kind))
    req = DecideFollowUp(
        1, question, question.text, Answer("I built a robot.", 1.0, 5.0), allow, settings()
    )

    async def run():
        client = _client(reply)
        try:
            return await LlmFollowUps(Brain([client]), None, random.Random(1), timeout_s=5).decide(
                req
            )
        finally:
            await client.aclose()

    return asyncio.run(run())


def test_reaction_never_carries_a_question() -> None:
    reply = {
        "relisten": False,
        "label": "good",
        "reaction": "Nice, hands-on work. What were you building there?",
        "followup": "",
    }
    moved_on = _decide(reply, allow=False)
    assert moved_on.reaction == "Nice, hands-on work." and not moved_on.text
    followed = _decide(reply, allow=True)
    assert followed.reaction == "Nice, hands-on work."
    assert followed.text == "What were you building there?"
    both = _decide({**reply, "followup": "Which part did you own?"}, allow=True)
    assert both.reaction == "Nice, hands-on work." and both.text == "Which part did you own?"


def test_mood_is_passed_through_and_unknown_moods_dropped() -> None:
    reply = {
        "relisten": False,
        "label": "no_example",
        "reaction": "That sounds a bit general.",
        "followup": "",
        "mood": "skeptical",
    }
    assert _decide(reply, allow=False).mood == "skeptical"
    assert _decide(reply, allow=True).mood == "skeptical"
    assert _decide({**reply, "mood": "furious"}, allow=False).mood is None


def test_a_bare_mood_or_label_word_is_never_spoken() -> None:
    reply = {
        "relisten": False,
        "label": "good",
        "reaction": "neutral",
        "followup": "",
        "mood": "neutral",
    }
    assert _decide(reply, allow=False).reaction is None
    assert _decide({**reply, "reaction": "Good."}, allow=False).reaction is None
    assert _decide({**reply, "reaction": "Fair enough."}, allow=False).reaction == "Fair enough."


def test_candidate_prompt_names_the_reply_field_and_allows_more_questions() -> None:
    from ibot.brain.prompts import followup_messages

    messages = followup_messages(
        "Before we wrap up, do you have any questions for me?",
        "Before we wrap up, do you have any questions for me?",
        "How are you?",
        "",
        "formal",
        False,
        "candidate",
    )
    text = "\n".join(m["content"] for m in messages)
    assert 'reply in "reaction"' in text
    assert '"relisten" to true' in text
