from __future__ import annotations

import math
import os
import random
from dataclasses import replace

import pytest

from ibot.face.anim import MOOD_HOLD, MOODS, POSE_KEYS, FaceAnimator
from ibot.face.model import FaceState
from ibot.messages import Phase


def _run(animator: FaceAnimator, state: FaceState, start: float, seconds: float, level=0.0):
    now = start
    for _ in range(round(seconds * 30)):
        now += 1 / 30
        a = animator.step(state, level, now, 1 / 30)
        assert all(math.isfinite(a.pose[k]) for k in POSE_KEYS)
        assert abs(a.head_y) < 30 and abs(a.gaze_x) <= 1.0
    return a, now


def test_cues_trigger_reactions_once() -> None:
    animator = FaceAnimator(random.Random(1))
    state = FaceState(phase=Phase.GREETING, expression="happy", cue="greet", cue_at=1.0)
    assert animator.step(state, 0.0, 1.05, 1 / 30).reaction == "greet"
    a, _ = _run(animator, state, 1.05, 2.0)
    assert a.reaction is None
    a = animator.step(replace(state, nod_at=4.0), 0.0, 4.1, 1 / 30)
    assert a.reaction == "nod"


def test_stale_cue_is_ignored() -> None:
    animator = FaceAnimator(random.Random(1))
    state = FaceState(phase=Phase.ASKING, cue="report", cue_at=1.0)
    assert animator.step(state, 0.0, 30.0, 1 / 30).reaction is None


def test_tap_acknowledges() -> None:
    animator = FaceAnimator(random.Random(1))
    animator.poke(1.0)
    assert animator.step(FaceState(phase=Phase.IDLE), 0.0, 1.03, 1 / 30).reaction == "ack"


def test_paused_goes_to_standby_without_blinking() -> None:
    animator = FaceAnimator(random.Random(1))
    a, _ = _run(animator, FaceState(phase=Phase.PAUSED), 0.0, 1.0)
    blink_at = a.blink_at
    a, _ = _run(animator, FaceState(phase=Phase.PAUSED), 1.0, 10.0)
    assert a.standby and a.pose["open"] < 0.2 and a.pose["glow"] < 0.75
    assert a.blink_at == blink_at


def test_idle_looks_around_and_blinks() -> None:
    animator = FaceAnimator(random.Random(3))
    seen: set[str] = set()
    blinks = 0
    now = 0.0
    state = FaceState(phase=Phase.IDLE)
    last_blink = animator.a.blink_at
    for _ in range(30 * 60):
        now += 1 / 30
        a = animator.step(state, 0.0, now, 1 / 30)
        if a.reaction:
            seen.add(a.reaction)
        if a.blink_at != last_blink:
            blinks += 1
            last_blink = a.blink_at
    assert len(seen) >= 2
    assert blinks >= 8


def test_talking_opens_and_closes_the_mouth() -> None:
    animator = FaceAnimator(random.Random(1))
    state = FaceState(phase=Phase.ASKING)
    opens = []
    now = 0.0
    for _ in range(60):
        now += 1 / 30
        opens.append(animator.step(state, 0.1, now, 1 / 30).mouth_open)
    assert animator.a.talk > 0.5
    assert max(opens[15:]) > 0.5 and min(opens[15:]) < 0.25
    a, _ = _run(animator, state, now, 0.5)
    assert a.mouth_open < 0.05


def test_mood_shows_then_fades() -> None:
    animator = FaceAnimator(random.Random(1))
    state = FaceState(phase=Phase.ASKING, mood="stern", mood_at=1.0)
    a, now = _run(animator, state, 1.0, 1.5)
    assert a.mood == "stern" and a.pose["lid"] > 0.35 and a.pose["curve"] < -0.1
    a, _ = _run(animator, state, now, MOOD_HOLD)
    assert a.mood == "" and a.pose["lid"] < 0.15
    idle = FaceState(phase=Phase.IDLE, mood="stern", mood_at=1.0)
    assert animator.step(idle, 0.0, 1.5, 1 / 30).mood == ""


def test_moods_look_different() -> None:
    pairs = [(a, b) for a in MOODS for b in MOODS if a < b]
    for a, b in pairs:
        assert any(abs(MOODS[a][k] - MOODS[b][k]) > 0.1 for k in POSE_KEYS), (a, b)


def test_thinking_looks_around_like_a_person() -> None:
    animator = FaceAnimator(random.Random(2))
    state = FaceState(phase=Phase.ACKNOWLEDGING, expression="thinking")
    looks = set()
    now = 0.0
    for _ in range(30 * 10):
        now += 1 / 30
        a = animator.step(state, 0.0, now, 1 / 30)
        looks.add((a.think_x, a.think_y))
    assert len(looks) >= 3
    assert abs(a.pose["skew"]) > 0.2 and a.pose["squeeze"] > 0.1


def test_every_scene_renders_headless() -> None:
    pytest.importorskip("pygame")
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from ibot.face.render import FaceWindow

    class Model:
        def __init__(self) -> None:
            self.state = FaceState()

        def snapshot(self) -> FaceState:
            return self.state

        def level(self) -> float:
            return 0.05

    model = Model()
    window = FaceWindow(model, fullscreen=False)
    window.open()
    try:
        now = 10.0
        for phase, expression, reaction in (
            (Phase.IDLE, "neutral", "ack"),
            (Phase.IDLE, "neutral", "scan"),
            (Phase.GREETING, "happy", "greet"),
            (Phase.LISTENING, "attentive", "perk"),
            (Phase.ACKNOWLEDGING, "thinking", "nod"),
            (Phase.PAUSED, "neutral", "slow_blink"),
            (Phase.DONE, "happy", "report"),
            *((Phase.ASKING, mood, "nod") for mood in MOODS),
        ):
            mood = expression if expression in MOODS else ""
            model.state = FaceState(
                phase=phase, expression=expression, listening=True, mood=mood, mood_at=now
            )
            window._animator.react(reaction, now)
            for _ in range(20):
                now += 1 / 30
                window.draw(model.state, now, 1 / 30)
    finally:
        window._pg.quit()


def test_long_captions_shrink_then_page_with_speech() -> None:
    from ibot.face.render import CAPTION_SIZES, caption_page

    class Font:
        def __init__(self, size: int) -> None:
            self.px = size // 2

        def size(self, text: str) -> tuple[int, int]:
            return len(text) * self.px, self.px * 2

    fonts = {size: Font(size) for size in CAPTION_SIZES}
    short = "Tell me about a project you're proud of."
    assert caption_page(fonts.get, lambda s: s, short, 700, 96, 0.0) == (CAPTION_SIZES[0], [short])
    text = " ".join(f"word{i}" for i in range(120))
    size, first = caption_page(fonts.get, lambda s: s, text, 700, 96, 0.0)
    assert size == CAPTION_SIZES[-1] and first[0].startswith("word0 ") and first[-1].endswith("…")
    _, later = caption_page(fonts.get, lambda s: s, text, 700, 96, 800.0)
    assert later != first and not later[0].startswith("word0 ")
    _, last = caption_page(fonts.get, lambda s: s, text, 700, 96, 10_000.0)
    assert last[-1].endswith("word119")


def test_page_stays_until_its_last_word_is_spoken() -> None:
    from ibot.face.render import caption_page

    class Font:
        def size(self, text: str) -> tuple[int, int]:
            return len(text) * 7, 14

    text = " ".join(f"w{i:03d}" for i in range(110))
    _, first = caption_page(lambda _: Font(), lambda s: s, text, 700, 96, 0.0)
    page_chars = sum(len(line) + 1 for line in first) - len(" …")
    _, still = caption_page(lambda _: Font(), lambda s: s, text, 700, 96, page_chars - 1)
    _, second = caption_page(lambda _: Font(), lambda s: s, text, 700, 96, page_chars)
    assert first[-1].endswith("…") and still == first and second[-1].endswith("w109")


def test_listening_nods_while_the_candidate_talks() -> None:
    animator = FaceAnimator(random.Random(2))
    state = FaceState(phase=Phase.LISTENING, expression="attentive", listening=True)
    seen: set[str | None] = set()
    now = 0.0
    for talking in (False, True):
        for _ in range(30 * 12):
            now += 1 / 30
            seen.add(animator.step(replace(state, user_talking=talking), 0.0, now, 1 / 30).reaction)
        if not talking:
            assert "listen_nod" not in seen
    assert "listen_nod" in seen


def test_eyes_jitter_and_blink_at_speech_pauses() -> None:
    animator = FaceAnimator(random.Random(4))
    state = FaceState(phase=Phase.ASKING, expression="neutral")
    blinks, gazes, averted = set(), set(), False
    now = 0.0
    for _ in range(12):
        for level in (0.1, 0.0):
            for _ in range(45):
                now += 1 / 30
                a = animator.step(state, level, now, 1 / 30)
                gazes.add(round(a.gaze_y, 3))
                averted = averted or now < a.avert_until
            blinks.add(a.blink_at)
    assert len(blinks) >= 6 and len(gazes) > 20 and averted


def test_blinks_close_fast_and_open_slowly() -> None:
    from ibot.face.anim import blink_factor

    assert blink_factor(0.0) == 1.0 and blink_factor(0.06) < 0.05
    assert blink_factor(0.03) < blink_factor(0.15)
    assert 0.0 < blink_factor(0.15) < 1.0 and blink_factor(0.18) == 1.0


def test_pupils_widen_with_interest_and_narrow_when_stern() -> None:
    from ibot.face.anim import POSES

    assert MOODS["stern"]["pupil"] < POSES["neutral"]["pupil"] < MOODS["impressed"]["pupil"]
    assert POSES["attentive"]["pupil"] > POSES["neutral"]["pupil"]


def test_thinking_glances_and_speech_aversion_beat_look_at() -> None:
    animator = FaceAnimator(random.Random(2))
    state = FaceState(phase=Phase.ACKNOWLEDGING, expression="thinking")
    person = (0.5, 0.1)
    aside = tracking = longest = run = 0
    now = 0.0
    for _ in range(30 * 12):
        now += 1 / 30
        animator.look_at(*person, now)
        a = animator.step(state, 0.0, now, 1 / 30)
        if (a.target_gx, a.target_gy) == person:
            tracking, run = tracking + 1, 0
        else:
            aside, run = aside + 1, run + 1
            longest = max(longest, run)
    assert aside > 30 and tracking > 3 * 30
    assert longest <= 1.3 * 30 + 1

    animator = FaceAnimator(random.Random(4))
    state = FaceState(phase=Phase.ASKING, expression="neutral")
    averted = tracked = 0
    for _ in range(10):
        for level in (0.0, 0.1):
            for _ in range(45):
                now += 1 / 30
                animator.look_at(*person, now)
                a = animator.step(state, level, now, 1 / 30)
                if now < a.avert_until:
                    assert (a.target_gx, a.target_gy) == (a.avert_x, a.avert_y)
                    averted += 1
                elif (a.target_gx, a.target_gy) == person:
                    tracked += 1
    assert averted > 0 and tracked > 30 * 10
