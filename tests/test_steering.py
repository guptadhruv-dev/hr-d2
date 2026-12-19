from __future__ import annotations

import json
import random

import httpx
import pytest
from helpers import CONFIG, GOOD_ANSWER, EngineDriver, settings

from ibot.brain.client import Brain, ChatClient
from ibot.brain.policy import LlmFollowUps, clean_ai_question, clean_focus
from ibot.brain.prompts import followup_messages
from ibot.engine.followups import wants_to_end
from ibot.messages import (
    BuildReport,
    DecideFollowUp,
    FollowUpDecided,
    Phase,
    UserTurnEnded,
)
from ibot.models import Answer, AnswerLabel, Question, QuestionKind
from ibot.services import RuleBasedFollowUps

DSA_1 = "Say you have a list of numbers. How would you find the one that appears twice?"
DSA_2 = "How would you check whether a string is a palindrome without extra memory?"


def answer(text: str) -> UserTurnEnded:
    return UserTurnEnded(Answer(text, thinking_s=1.0, duration_s=20.0))


def ask(d: EngineDriver, text: str) -> DecideFollowUp:
    return next(m for m in d.send(answer(text)) if isinstance(m, DecideFollowUp))


def listening(question_count: int = 3, **changes: object) -> EngineDriver:
    d = EngineDriver()
    d.start(warmup=False, question_count=question_count, followups_per_question=1, **changes)
    d.finish_speech()
    d.finish_speech()
    assert d.engine.phase is Phase.LISTENING
    return d


def reach_listening(d: EngineDriver) -> None:
    while d.engine.phase is Phase.ASKING:
        d.finish_speech()
    assert d.engine.phase is Phase.LISTENING


def test_asking_to_end_closes_politely_and_drops_the_request() -> None:
    d = listening()
    req = ask(d, "Sorry, I want to end this interview right now.")
    assert req.allow_switch
    out = d.send(
        FollowUpDecided(
            req.request_id, AnswerLabel.TOO_SHORT, reaction="Sure, we can stop here.", end=True
        )
    )
    assert d.engine.phase is Phase.CLOSING
    assert d.said()[-2:][0] == "Sure, we can stop here."
    report = next(m for m in out if isinstance(m, BuildReport))
    assert report.transcript.turns == ()


def test_a_real_answer_that_ends_with_goodbye_is_kept() -> None:
    d = listening()
    req = ask(d, GOOD_ANSWER + " Anyway, I have to go now.")
    out = d.send(FollowUpDecided(req.request_id, AnswerLabel.GOOD, end=True))
    assert "let's" in d.said()[-2].lower() or "stop" in d.said()[-2].lower()
    report = next(m for m in out if isinstance(m, BuildReport))
    assert [t.label for t in report.transcript.turns] == [AnswerLabel.GOOD]


def test_switching_to_dsa_replaces_the_planned_questions_and_skips_scoring() -> None:
    d = listening(question_count=3, candidate_questions=True)
    first_bank = d.engine._question
    req = ask(d, "Can you ask me DSA questions instead?")
    d.send(
        FollowUpDecided(
            req.request_id,
            AnswerLabel.TOO_SHORT,
            reaction="Sure, let's do that.",
            switch=True,
            focus="DSA questions",
            focus_kind="technical",
            next_question=DSA_1,
        )
    )
    assert d.said()[-2:] == ["Sure, let's do that.", DSA_1]
    assert d.engine._question.text == DSA_1
    assert d.engine._question.id != first_bank.id
    reach_listening(d)

    req = ask(d, "I would put each number in a set and stop when I see one twice.")
    assert (req.focus, req.focus_kind) == ("DSA questions", "technical")
    d.send(FollowUpDecided(req.request_id, AnswerLabel.NO_EXAMPLE, next_question=DSA_2))
    assert d.engine._question.text == DSA_2
    turns = d.engine.transcript().turns
    assert [(t.prompt, t.label) for t in turns] == [(DSA_1, None)]
    reach_listening(d)

    req = ask(d, "Two pointers from both ends, comparing as they move in.")
    d.send(FollowUpDecided(req.request_id, AnswerLabel.GOOD))
    assert d.engine._question.kind is QuestionKind.MAIN
    assert d.engine._question.text not in (DSA_1, DSA_2)


def test_going_back_to_normal_questions_clears_the_focus() -> None:
    d = listening(question_count=3)
    req = ask(d, "Let's just chat casually.")
    d.send(
        FollowUpDecided(
            req.request_id,
            AnswerLabel.TOO_SHORT,
            switch=True,
            focus="a casual chat",
            focus_kind="casual",
            next_question="What do you like to do on weekends?",
        )
    )
    reach_listening(d)
    req = ask(d, "Okay, actually go back to the normal interview questions please.")
    d.send(FollowUpDecided(req.request_id, AnswerLabel.TOO_SHORT, switch=True))
    assert d.engine._focus == ""
    assert d.engine._question.id.startswith("ai") is False
    reach_listening(d)
    assert ask(d, GOOD_ANSWER).focus == ""


def test_stale_or_disallowed_switches_are_ignored() -> None:
    d = listening(question_count=2)
    req = ask(d, "Ask me DSA questions.")
    d.send(FollowUpDecided(req.request_id + 5, AnswerLabel.GOOD, switch=True, focus="x"))
    assert d.engine._focus == ""
    d.engine._switches = 4
    d.send(
        FollowUpDecided(
            req.request_id,
            AnswerLabel.GOOD,
            reaction="Sure, DSA it is.",
            switch=True,
            focus="DSA",
            focus_kind="technical",
            next_question=DSA_1,
        )
    )
    assert d.engine._focus == ""
    assert "Sure, DSA it is." not in d.said()


def test_end_request_rule() -> None:
    for text in (
        "I want to end this interview right now.",
        "Let's stop here.",
        "Can we stop the interview?",
        "I'd like to stop.",
        "Sorry, I have to go.",
        "That's enough for today.",
    ):
        assert wants_to_end(text), text
    for text in (
        "I don't want to end the interview.",
        "We wanted to finish the project before Friday.",
        GOOD_ANSWER + " So we decided to stop the interview process for that vendor.",
        "My goal is to finish strong.",
    ):
        assert not wants_to_end(text), text


@pytest.mark.asyncio
async def test_rules_end_on_request_and_never_probe_unscored_answers() -> None:
    rules = RuleBasedFollowUps(CONFIG.followups, random.Random(0))
    bank = Question("q", "Tell me about a challenge.", "challenge")
    dsa = Question("ai1", DSA_1, "DSA", scored=False)

    def req(question: Question, text: str) -> DecideFollowUp:
        return DecideFollowUp(1, question, question.text, Answer(text, 1.0, 5.0), True, settings())

    assert (await rules.decide(req(bank, "Let's stop here."))).end
    assert (await rules.decide(req(bank, "It was hard."))).text
    assert not (await rules.decide(req(dsa, "Use a hash set."))).text


def test_ai_question_and_focus_cleaning() -> None:
    assert clean_ai_question(f'"{DSA_1}" Then explain.') == DSA_1
    assert clean_ai_question("Implement `dedupe(arr)` returning a list?") == ""
    assert clean_ai_question("Explain quicksort.") == ""
    assert clean_ai_question(" ".join(["word"] * 100) + "?") == ""
    assert clean_focus('"Data structures and algorithms questions."') == (
        "Data structures and algorithms questions"
    )
    assert clean_focus("normal interview questions") == ""
    assert clean_focus("the regular behavioural questions.") == ""


def test_system_prompt_stays_identical_when_the_focus_changes() -> None:
    plain = followup_messages("Q1", "Q1", "a", "drone pilot", "warm", True)
    focused = followup_messages(
        "Q2",
        "Q2",
        "b",
        "drone pilot",
        "warm",
        True,
        history=(("Q1", "a"),),
        focus="DSA questions",
        focus_kind="technical",
        allow_switch=False,
    )
    assert plain[0] == focused[0]
    assert "DSA questions" in focused[1]["content"]
    assert 'never set "action" to "switch"' in focused[1]["content"]


def _policy(reply: dict) -> tuple[LlmFollowUps, ChatClient]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        content = json.dumps(reply)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = ChatClient("mac", "http://fake/v1", "m", transport=httpx.MockTransport(handler))
    return LlmFollowUps(Brain([client]), None, random.Random(1), timeout_s=5), client


def _reply(**changes: object) -> dict:
    base = {
        "relisten": False,
        "label": "good",
        "reaction": "Okay.",
        "followup": "",
        "mood": "neutral",
        "action": "continue",
        "focus": "",
        "focus_kind": "behavioural",
        "next_question": "",
    }
    return {**base, **changes}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expect"),
    [
        (_reply(action="end", reaction="Sure, let's stop. Why?"), {"end": True}),
        (
            _reply(
                action="switch",
                focus="DSA questions",
                focus_kind="technical",
                next_question=DSA_1,
                reaction="Sure.",
            ),
            {"switch": True, "focus": "DSA questions", "next_question": DSA_1},
        ),
        (
            _reply(action="switch", focus="DSA", next_question="Write `code`?", reaction="Sure."),
            {"switch": False, "reaction": None},
        ),
    ],
)
async def test_policy_reads_the_action(reply: dict, expect: dict) -> None:
    policy, client = _policy(reply)
    question = Question("q", "Tell me about a challenge.", "challenge")
    req = DecideFollowUp(
        1,
        question,
        question.text,
        Answer("Can we do something else?", 1.0, 5.0),
        False,
        settings(),
        allow_switch=True,
    )
    try:
        decided = await policy.decide(req)
    finally:
        await client.aclose()
    for key, value in expect.items():
        assert getattr(decided, key) == value, key
    if decided.end:
        assert decided.reaction == "Sure, let's stop."


@pytest.mark.asyncio
async def test_a_missing_next_question_is_asked_for_once() -> None:
    bodies: list[dict] = []
    replies = [
        _reply(focus="DSA questions", focus_kind="technical"),
        {"next_question": DSA_2},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        content = json.dumps(replies[len(bodies) - 1])
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = ChatClient("mac", "http://fake/v1", "m", transport=httpx.MockTransport(handler))
    client._known = True
    client._checked_at = 1e18
    policy = LlmFollowUps(Brain([client]), None, random.Random(1), timeout_s=5)
    question = Question("ai1", DSA_1, "DSA questions", scored=False)
    req = DecideFollowUp(
        1,
        question,
        question.text,
        Answer("A hash set.", 1.0, 5.0),
        False,
        settings(),
        focus="DSA questions",
        focus_kind="technical",
        allow_switch=True,
    )
    try:
        decided = await policy.decide(req)
    finally:
        await client.aclose()
    assert decided.next_question == DSA_2
    assert bodies[1]["messages"][: len(bodies[0]["messages"])] == bodies[0]["messages"]
