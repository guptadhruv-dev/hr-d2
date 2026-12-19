from __future__ import annotations

import asyncio

from ibot.bus import Bus
from ibot.face.anim import blink_factor, nod_offset
from ibot.face.model import FaceModel
from ibot.messages import (
    Gesture,
    Listen,
    PersonSeen,
    Phase,
    PhaseChanged,
    Say,
    SetExpression,
    ShowMood,
    SpeechFinished,
    SpeechStarted,
    UserSpeechStarted,
    UserTurnEnded,
)
from ibot.models import Answer


def test_face_model_tracks_captions_and_listening() -> None:
    async def run() -> None:
        bus = Bus()
        model = FaceModel(bus, clock=lambda: 42.0)
        for msg in (
            PhaseChanged(Phase.IDLE, Phase.ASKING),
            SetExpression("attentive"),
            SetExpression("bogus"),
            Say("u1", "Tell me about yourself."),
        ):
            bus.publish(msg)
        await bus.drain()
        assert model.snapshot().robot_caption == ""
        bus.publish(SpeechStarted("u1"))
        await bus.drain()
        s = model.snapshot()
        assert s.robot_caption == "Tell me about yourself." and s.caption_at == 42.0
        assert not s.mac_brain
        model.set_mac_brain(True)
        assert model.snapshot().mac_brain
        assert s.expression == "attentive"
        bus.publish(Listen("q"))
        await bus.drain()
        assert model.snapshot().listening
        bus.publish(UserTurnEnded(Answer("I am a student.", 1.0, 2.0)))
        bus.publish(Gesture("nod"))
        await bus.drain()
        s = model.snapshot()
        assert not s.listening and s.nod_at == 42.0 and s.robot_caption == ""
        bus.publish(PersonSeen(-0.6, 0.1, 0.2))
        await bus.drain()
        s = model.snapshot()
        assert s.person_x == -0.6 and s.person_y == 0.1 and s.person_at == 42.0
        bus.publish(ShowMood("skeptical"))
        await bus.drain()
        assert model.snapshot().mood == "skeptical" and model.snapshot().mood_at == 42.0
        bus.publish(UserTurnEnded(Answer("Fine.", 1.0, 2.0)))
        await bus.drain()
        assert model.snapshot().mood == ""
        bus.publish(PhaseChanged(Phase.DONE, Phase.IDLE))
        await bus.drain()
        assert model.snapshot().robot_caption == ""
        await bus.close()

    asyncio.run(run())


def test_animation_curves_are_bounded() -> None:
    assert nod_offset(-1) == 0 and nod_offset(1) == 0
    assert max(abs(nod_offset(t / 100)) for t in range(80)) <= 14
    assert blink_factor(0.08) < 0.1 and blink_factor(1) == 1


def test_face_learns_the_voice_speed_and_who_is_talking() -> None:
    async def run() -> None:
        bus = Bus()
        clock = [0.0]
        model = FaceModel(bus, clock=lambda: clock[0])
        text = "x" * 60
        for uid in ("a", "b"):
            bus.publish(Say(uid, text))
            bus.publish(SpeechStarted(uid))
            await bus.drain()
            clock[0] += 2.0
            bus.publish(SpeechFinished(uid))
            await bus.drain()
        assert 20.0 < model.snapshot().speech_cps < 30.0 and model.snapshot().caption_done
        bus.publish(Listen("q"))
        bus.publish(UserSpeechStarted())
        await bus.drain()
        assert model.snapshot().user_talking and model.snapshot().cue == "perk"
        bus.publish(UserTurnEnded(Answer("Done.", 1.0, 2.0)))
        await bus.drain()
        assert not model.snapshot().user_talking
        await bus.close()

    asyncio.run(run())


def test_head_turn_is_tracked_for_eye_compensation() -> None:
    from ibot.messages import HeadTurned

    async def run() -> None:
        bus = Bus()
        model = FaceModel(bus)
        bus.publish(HeadTurned(0.4))
        await bus.drain()
        assert model.snapshot().head_x == 0.4

    asyncio.run(run())


def test_joined_lines_share_one_caption() -> None:
    async def run() -> None:
        bus = Bus()
        model = FaceModel(bus, clock=lambda: 7.0)
        bus.publish(Say("u1", "Fair enough."))
        bus.publish(Say("u2", "What did you do next?"))
        bus.publish(SpeechStarted("u1"))
        bus.publish(SpeechStarted("u2", continues=True))
        await bus.drain()
        s = model.snapshot()
        assert s.robot_caption == "Fair enough. What did you do next?" and s.caption_at == 7.0
        bus.publish(SpeechFinished("u1"))
        await bus.drain()
        assert not model.snapshot().caption_done
        bus.publish(SpeechFinished("u2"))
        await bus.drain()
        assert model.snapshot().caption_done
        await bus.close()

    asyncio.run(run())
