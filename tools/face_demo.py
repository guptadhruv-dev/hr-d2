from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ibot.analytics.report import Report
from ibot.face.model import FaceState
from ibot.messages import Phase

REPORT = Report(
    session_id="demo",
    questions_asked=3,
    questions_answered=3,
    avg_answer_s=48.0,
    avg_thinking_s=2.1,
    avg_wpm=138.0,
    fillers_per_min=2.0,
    top_filler="um",
    headline="Clear, confident answers with concrete examples.",
    strengths=("You gave a specific result with numbers.", "Good pace and eye contact."),
    improvements=("Say what you learned at the end of each story.",),
    turns=(),
)

LINKS = (("Scan to fill in your details", "http://hr-d2.local:8000"),)

SCENES = [
    ("idle", 10.0, FaceState(phase=Phase.IDLE, links=LINKS), None, False),
    (
        "preparing",
        3.0,
        FaceState(
            phase=Phase.PREPARING, expression="thinking", robot_caption="Reading your résumé…"
        ),
        None,
        False,
    ),
    (
        "greeting",
        4.0,
        FaceState(phase=Phase.GREETING, expression="happy", robot_caption="Hi! I'm HR-D2. Ready?"),
        "greet",
        True,
    ),
    (
        "asking",
        4.0,
        FaceState(
            phase=Phase.ASKING,
            expression="neutral",
            robot_caption="Tell me about a project you're proud of.",
        ),
        None,
        True,
    ),
    (
        "listening",
        5.0,
        FaceState(phase=Phase.LISTENING, expression="attentive", listening=True, user_talking=True),
        "perk",
        False,
    ),
    (
        "thinking",
        4.0,
        FaceState(
            phase=Phase.ACKNOWLEDGING, expression="thinking", robot_caption="Mm-hm, interesting."
        ),
        "nod",
        False,
    ),
    *(
        (
            f"mood_{mood}",
            3.0,
            FaceState(phase=Phase.ASKING, expression="neutral", mood=mood, robot_caption=line),
            "mood",
            True,
        )
        for mood, line in (
            ("pleased", "That's a clear, relevant example."),
            ("impressed", "Cutting the wait time in half is a real result."),
            ("curious", "A robot that sorts recycling. Interesting."),
            ("skeptical", "That sounds quite general so far."),
            ("stern", "Let's keep this to the interview, please."),
            ("concerned", "That sounds like a hard week."),
        )
    ),
    ("paused", 5.0, FaceState(phase=Phase.PAUSED, expression="neutral"), None, False),
    (
        "done",
        6.0,
        FaceState(phase=Phase.DONE, expression="happy", report=REPORT, session_id="demo"),
        "report",
        False,
    ),
]


class DemoModel:
    def __init__(self) -> None:
        self.index = 0
        self.started = time.monotonic()
        self.state = SCENES[0][2]
        self.auto = True
        self.enter(0)

    def enter(self, index: int) -> None:
        self.index = index % len(SCENES)
        self.started = time.monotonic()
        _, _, state, cue, _ = SCENES[self.index]
        if cue == "nod":
            state = replace(state, nod_at=self.started)
        elif cue == "mood":
            state = replace(state, mood_at=self.started)
        elif cue:
            state = replace(state, cue=cue, cue_at=self.started)
        self.state = replace(state, mac_brain=True)

    def snapshot(self) -> FaceState:
        if self.auto and time.monotonic() - self.started > SCENES[self.index][1]:
            self.enter(self.index + 1)
        return self.state

    def level(self) -> float:
        if not SCENES[self.index][4]:
            return 0.0
        t = time.monotonic() - self.started
        return max(0.0, 0.1 * abs(math.sin(t * 11)) * (0.5 + 0.5 * math.sin(t * 2.3)))

    def key(self, name: str) -> None:
        if name in ("start", "skip"):
            self.auto = False
            self.enter(self.index + 1)
        elif name == "repeat":
            self.auto = True
        elif name == "pause":
            self.auto = False
            self.enter(next(i for i, s in enumerate(SCENES) if s[0] == "paused"))


def shots(out: Path, scale: float = 1.0) -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from ibot.face.render import HEIGHT, WIDTH, FaceWindow

    model = DemoModel()
    window = FaceWindow(model, fullscreen=False)
    window.open()
    if scale != 1.0:
        window._window = None
        window._display = window._pg.Surface((round(WIDTH * scale), round(HEIGHT * scale)))
        window._layout()
    out.mkdir(parents=True, exist_ok=True)
    names = [scene[0] for scene in SCENES]
    plan = [
        ("idle", "idle", 1.0, None),
        ("idle_glance", "idle", 0.8, "glance"),
        ("idle_tap", "idle", 0.3, "ack"),
        ("greeting", "greeting", 0.5, None),
        ("asking", "asking", 1.13, None),
        ("listening", "listening", 1.0, None),
        ("thinking", "thinking", 1.5, None),
        ("thinking_later", "thinking", 3.5, None),
        *((name, name, 1.2, None) for name in names if name.startswith("mood_")),
        ("paused", "paused", 2.5, None),
        ("done", "done", 0.8, None),
    ]
    clock = 100.0
    for name, scene, seconds, react in plan:
        model.enter(names.index(scene))
        model.auto = False
        model.started = clock
        model.state = replace(
            model.state,
            nod_at=clock if model.state.nod_at > 0 else model.state.nod_at,
            cue_at=clock if model.state.cue else model.state.cue_at,
            mood_at=clock if model.state.mood else model.state.mood_at,
        )
        if react:
            window._animator.react(react, clock)
        for _ in range(round(seconds * 30)):
            clock += 1 / 30
            window.draw(model.state, clock, 1 / 30)
        window._pg.image.save(window._screen, str(out / f"{name}.png"))
        print(out / f"{name}.png")
    window._pg.quit()


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview the HR-D2 face without the robot")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--shots", type=Path, help="save one PNG per scene here and exit")
    parser.add_argument("--scale", type=float, default=1.0, help="pixel scale for --shots")
    args = parser.parse_args()
    if args.shots:
        shots(args.shots, args.scale)
        return 0
    from ibot.face.render import FaceWindow

    model = DemoModel()
    stop = threading.Event()

    def on_key(name: str) -> None:
        if name == "quit":
            stop.set()
        else:
            model.key(name)

    print("space/s = next scene · r = auto-play · p = sleep · click the face · q = quit")
    FaceWindow(model, fullscreen=args.fullscreen).run(on_key, stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
