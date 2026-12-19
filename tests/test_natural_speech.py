from __future__ import annotations

import asyncio
import random
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
import pytest
from helpers import BANK, settings

from ibot.brain.policy import shorten, without_ack
from ibot.brain.prompts import FOLLOWUP_SCHEMA, LABELS, followup_messages
from ibot.bus import Bus
from ibot.config import load_config
from ibot.engine.lines import _BY_TONE, Lines, warm_lines
from ibot.engine.machine import InterviewEngine
from ibot.engine.planner import build_plan, role_phrase
from ibot.messages import (
    DecideFollowUp,
    FollowUpDecided,
    PlanReady,
    PreparePlan,
    Say,
    SessionRequested,
    SpeechFinished,
    SpeechStarted,
    UserTurnEnded,
)
from ibot.models import Answer, AnswerLabel, CandidateProfile
from ibot.speech.voice import MacSynth, Voice, spoken

LONG = "I rewrote the deploy script myself and the failures dropped a lot after that."
ACKS = set(_BY_TONE["warm"]["quick_ack"])
CANNED = set(_BY_TONE["warm"]["ack"])


class Driver:
    def __init__(self, *, quick_ack: bool = True, name: str = "") -> None:
        self.engine = InterviewEngine(random.Random(0), quick_ack=quick_ack)
        self.out: list = []
        s = settings(warmup=False, question_count=2, followups_per_question=1)
        msgs = self.send(SessionRequested("s1", s, CandidateProfile(name=name)))
        prep = next(m for m in msgs if isinstance(m, PreparePlan))
        self.send(PlanReady("s1", build_plan(BANK, prep.settings, random.Random(0))))

    def send(self, event) -> list:
        msgs = self.engine.handle(event)
        self.out += msgs
        return msgs

    def finish(self) -> None:
        say = next(m for m in reversed(self.out) if isinstance(m, Say))
        self.send(SpeechFinished(say.utterance_id))

    def answer(self, text: str = LONG) -> list:
        return self.send(UserTurnEnded(Answer(text, 1.0, 10.0)))

    def said(self) -> list[str]:
        return [m.text for m in self.out if isinstance(m, Say)]


def _listening(d: Driver) -> Driver:
    d.finish()
    d.finish()
    return d


def test_quick_ack_is_said_and_passed_to_the_brain() -> None:
    with mock.patch("ibot.engine.machine._ACK_CHANCE", 1.0):
        d = _listening(Driver())
        msgs = d.answer()
    says = [m for m in msgs if isinstance(m, Say)]
    req = next(m for m in msgs if isinstance(m, DecideFollowUp))
    assert len(says) == 1 and says[0].text in ACKS
    assert req.ack == says[0].text


def test_no_quick_ack_for_short_answers_questions_repeats_or_when_off() -> None:
    with mock.patch("ibot.engine.machine._ACK_CHANCE", 1.0):
        for text in ("Yes.", "What do you mean by a deadline exactly?"):
            d = _listening(Driver())
            msgs = d.answer(text)
            assert not any(isinstance(m, Say) for m in msgs)
            assert next(m for m in msgs if isinstance(m, DecideFollowUp)).ack == ""
        d = _listening(Driver())
        question = d.said()[-1]
        d.answer("Sorry, could you repeat the question?")
        assert d.said()[-1] == question and not ACKS & set(d.said())
        d = _listening(Driver(quick_ack=False))
        assert not any(isinstance(m, Say) for m in d.answer())


def test_no_canned_ack_after_a_quick_ack() -> None:
    with mock.patch("ibot.engine.machine._ACK_CHANCE", 1.0):
        d = _listening(Driver())
        req = next(m for m in d.answer() if isinstance(m, DecideFollowUp))
        d.send(FollowUpDecided(req.request_id, AnswerLabel.GOOD))
    assert not CANNED & set(d.said())
    assert d.said()[-1].endswith((".", "?"))


def test_intro_uses_the_first_name() -> None:
    assert Driver(name="Dhruv Gupta").said()[0].startswith("Hi Dhruv, I'm HR-D2.")
    assert Driver().said()[0].startswith("Hi, I'm HR-D2.")


def test_reaction_drops_a_repeated_ack_and_long_tails() -> None:
    assert without_ack("Okay, so the checklist got adopted.", "Okay.") == (
        "So the checklist got adopted."
    )
    assert without_ack("Right. That deadline was tight.", "Mm-hm.") == "That deadline was tight."
    assert without_ack("Okay.", "Okay.") == ""
    assert without_ack("Okay, sure.", "") == "Okay, sure."
    assert without_ack("Right now you sound unsure.", "Okay.") == "Right now you sound unsure."
    long = "That was a hard call. " + " ".join(["word"] * 140) + "."
    assert shorten(long) == "That was a hard call."
    assert shorten("Got it.") == "Got it."


def test_prompt_keeps_a_stable_prefix_and_bans_assistant_talk() -> None:
    def build(**kw):
        return followup_messages("Q?", "Q?", "An answer.", "nurse", "warm", **kw)

    a = build(allow_followup=True, recent_lines=("Okay.",), ack="Right.")
    b = build(allow_followup=False, history=(("Q0?", "A0."),))
    assert a[0]["content"] == b[0]["content"]
    system, user = a[0]["content"], a[1]["content"]
    assert "Certainly" in system and "praise-then-but" in system
    assert "a real interviewer" in system and "Never refuse" in system
    assert 'You already said "Right."' in user and "- Okay." in user
    assert user.index("Your current question") < user.index("Instructions for this turn")
    assert FOLLOWUP_SCHEMA["properties"]["label"]["enum"] == LABELS


def test_role_phrase_reads_naturally() -> None:
    assert role_phrase("Drone Pilot") == "this drone pilot role"
    assert role_phrase("software engineering internship") == "this software engineering internship"
    assert role_phrase("AI Research Assistant") == "this AI research assistant role"
    assert role_phrase("  ") == "this role"


def test_spoken_text_is_cleaned_for_the_voice() -> None:
    p = (("HR-D2", "H R D 2"),)
    assert spoken('He said "fine" — then left; we moved on.', p) == (
        "He said fine, then left. we moved on."
    )
    assert spoken("Sales rose 40% in 2020–2021 & stayed, e.g. at HR-D2.", p) == (
        "Sales rose 40 percent in 2020 to 2021 and stayed, for example at H R D 2."
    )
    assert spoken("I'm fine - mostly.", p) == "I'm fine, mostly."
    assert spoken("A follow-up question.", p) == "A follow-up question."


def test_warm_lines_put_quick_acks_first() -> None:
    lines = warm_lines()
    assert lines[0].id.startswith("quick_ack.")
    assert {line.text for line in lines} >= ACKS


def test_lines_have_no_assistant_phrases() -> None:
    rng = random.Random(0)
    for tone in ("warm", "neutral", "formal"):
        lines = Lines(tone, rng)
        for category in ("ack", "transition", "quick_ack"):
            assert "Let us" not in lines.pick(category).text


class Speaker:
    level = 0.0

    def __init__(self) -> None:
        self.played: list[int] = []

    def play_stream(self, chunks, rate: int) -> bool:
        self.played.append(sum(np.asarray(c).size for c in chunks))
        return True

    def stop(self) -> None:
        pass


class Synth:
    def synth(self, text: str):
        return np.zeros(4, np.float32), 24000

    def warm(self, texts) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_mac_voice_joins_a_reaction_and_the_next_question(tmp_path: Path) -> None:
    spoken_texts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200, json={"status": "ok", "model": "m", "voice": "v", "sample_rate": 24000}
            )
        import json

        spoken_texts.append(json.loads(request.content)["text"])
        return httpx.Response(200, content=iter([b"\x00\x01" * 8]))

    cfg = load_config(
        overrides={"speech": {"tts_cache_dir": str(tmp_path), "mac_voice_url": "http://mac"}}
    ).speech
    mac = MacSynth(cfg, transport=httpx.MockTransport(handler))
    assert mac.available()
    bus = Bus()
    started: list[tuple[str, bool]] = []
    finished: list[str] = []
    bus.subscribe(SpeechStarted, lambda m: started.append((m.utterance_id, m.continues)))
    bus.subscribe(SpeechFinished, lambda m: finished.append(m.utterance_id))
    with mock.patch("ibot.speech.voice.warm_lines", return_value=[]):
        voice = Voice(bus, cfg, Speaker(), Synth(), mac)
        bus.publish(Say("u1", "Fair enough."))
        bus.publish(Say("u2", "What did you do next?"))
        for _ in range(200):
            if len(finished) == 2:
                break
            await asyncio.sleep(0.01)
    assert "Fair enough. What did you do next?" in spoken_texts
    assert started == [("u1", False), ("u2", True)]
    assert finished == ["u1", "u2"]
    await voice.close()
    await bus.close()
