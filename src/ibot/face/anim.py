from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import NamedTuple

from ibot.face.model import FaceState
from ibot.messages import Phase

POSE_KEYS = (
    "open",
    "lid",
    "smile",
    "brow_l",
    "brow_r",
    "curve",
    "tilt",
    "glow",
    "skew",
    "squeeze",
    "pupil",
)

_BASE = {
    "open": 0.92,
    "lid": 0.08,
    "smile": 0.04,
    "brow_l": 0.0,
    "brow_r": 0.0,
    "curve": 0.05,
    "tilt": 0.0,
    "glow": 1.0,
    "skew": 0.0,
    "squeeze": 0.0,
    "pupil": 0.44,
}


def _pose(**changes: float) -> dict[str, float]:
    return {**_BASE, **changes}


POSES = {
    "neutral": _pose(),
    "happy": _pose(open=0.88, lid=0.0, smile=0.28, brow_l=0.15, brow_r=0.15, curve=0.45),
    "thinking": _pose(
        open=0.8,
        lid=0.12,
        smile=0.0,
        brow_l=0.45,
        brow_r=-0.1,
        curve=-0.05,
        tilt=-0.2,
        squeeze=0.35,
        pupil=0.4,
    ),
    "attentive": _pose(
        open=1.0, lid=0.1, smile=0.04, brow_l=0.1, brow_r=0.1, curve=0.1, tilt=0.12, pupil=0.5
    ),
    "idle": _pose(open=0.95, lid=0.03, smile=0.1, curve=0.2),
    "standby": _pose(open=0.1, lid=0.0, smile=0.0, curve=0.0, glow=0.45),
}


MOOD_HOLD = 6.0

MOODS = {
    "neutral": _pose(),
    "pleased": _pose(open=0.9, lid=0.0, smile=0.2, brow_l=0.1, brow_r=0.1, curve=0.35, pupil=0.5),
    "impressed": _pose(
        open=1.08, lid=0.0, smile=0.3, brow_l=0.35, brow_r=0.35, curve=0.6, tilt=0.08, pupil=0.58
    ),
    "curious": _pose(open=1.06, lid=0.0, brow_l=0.8, brow_r=0.0, curve=0.05, tilt=0.28, pupil=0.54),
    "skeptical": _pose(
        open=0.68,
        lid=0.12,
        brow_l=0.4,
        brow_r=-0.3,
        curve=-0.08,
        tilt=-0.12,
        skew=0.7,
        squeeze=0.2,
        pupil=0.36,
    ),
    "stern": _pose(
        open=0.74,
        lid=0.5,
        smile=0.0,
        brow_l=-0.25,
        brow_r=-0.25,
        curve=-0.2,
        squeeze=0.25,
        pupil=0.32,
    ),
    "concerned": _pose(
        open=0.92, lid=-0.35, smile=0.0, brow_l=0.3, brow_r=0.3, curve=-0.35, tilt=0.12
    ),
}

THINK_LOOKS = ((-0.6, -0.6), (0.55, -0.55), (-0.45, 0.2), (0.05, -0.7), (0.5, 0.15))
ASIDE_S = (0.8, 1.3)


class Reaction(NamedTuple):
    duration: float
    pose: dict[str, float]
    nod: float = 0.0


REACTIONS = {
    "perk": Reaction(0.6, {"open": 1.1, "brow_l": 0.3, "brow_r": 0.3, "pupil": 0.56}),
    "nod": Reaction(0.8, {"open": 0.85, "smile": 0.25}),
    "greet": Reaction(1.4, {"smile": 0.32, "curve": 0.5, "brow_l": 0.2, "brow_r": 0.2}, 6.0),
    "report": Reaction(1.6, {"smile": 0.32, "curve": 0.55, "brow_l": 0.15, "brow_r": 0.15}, 6.0),
    "ack": Reaction(0.9, {"open": 1.08, "tilt": 0.25, "brow_l": 0.25, "brow_r": 0.25}),
    "glance": Reaction(1.6, {}),
    "scan": Reaction(2.4, {"lid": 0.1}),
    "slow_blink": Reaction(0.9, {}),
    "listen_nod": Reaction(0.9, {"smile": 0.1, "brow_l": 0.15, "brow_r": 0.15}, 3.5),
}

IDLE_TRICKS = ("glance", "scan", "slow_blink")


@dataclass(slots=True)
class Anim:
    pose: dict[str, float] = field(default_factory=lambda: dict(POSES["idle"]))
    talk: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    target_gx: float = 0.0
    target_gy: float = 0.0
    next_saccade: float = 0.0
    blink_at: float = -10.0
    next_blink: float = 2.0
    double_blink: bool = False
    head_x: float = 0.0
    head_y: float = 0.0
    reaction: str | None = None
    reaction_at: float = -10.0
    next_trick: float = 6.0
    look_x: float = 0.0
    look_y: float = 0.0
    look_until: float = -10.0
    standby: bool = False
    mouth_open: float = 0.0
    syl_phase: float = 0.0
    syl_rate: float = 6.0
    mood: str = ""
    think_at: float = 0.0
    think_x: float = -0.6
    think_y: float = -0.6
    think_until: float = -10.0
    micro_x: float = 0.0
    micro_y: float = 0.0
    next_micro: float = 0.0
    speaking: bool = False
    loud_at: float = -10.0
    quiet_at: float = -10.0
    avert_x: float = 0.0
    avert_y: float = 0.0
    avert_until: float = -10.0
    brow_at: float = -10.0
    next_listen_nod: float = 0.0


def approach(value: float, target: float, dt: float, rate: float) -> float:
    return value + (target - value) * (1.0 - math.exp(-dt * rate))


def nod_offset(since: float) -> float:
    if not 0.0 <= since < 0.8:
        return 0.0
    return math.sin(since / 0.4 * 2 * math.pi) * 14.0 * (1.0 - since / 0.8)


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def blink_factor(since: float, duration: float = 0.18) -> float:
    if not 0.0 <= since < duration:
        return 1.0
    shut, opens = 0.3 * duration, 0.4 * duration
    if since < shut:
        return 1.0 - _smooth(since / shut)
    return _smooth((since - opens) / (duration - opens))


def pulse(since: float, duration: float) -> float:
    if not 0.0 <= since < duration:
        return 0.0
    return math.sin(since / duration * math.pi)


def head_nod(since: float, duration: float, amplitude: float) -> float:
    if not 0.0 <= since < duration or amplitude <= 0:
        return 0.0
    return math.sin(since / duration * math.pi * 2) * amplitude * (1.0 - since / duration)


class FaceAnimator:
    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self.a = Anim()
        self._seen_cue = -10.0
        self._seen_nod = -10.0

    def react(self, name: str, now: float) -> None:
        if name not in REACTIONS:
            return
        a = self.a
        a.reaction = name
        a.reaction_at = now
        if name == "slow_blink":
            a.blink_at = now
            a.double_blink = True
            a.next_blink = now + 0.35

    def poke(self, now: float) -> None:
        self.react("ack", now)

    def look_at(self, x: float, y: float, now: float) -> None:
        a = self.a
        a.look_x = max(-1.0, min(1.0, x))
        a.look_y = max(-1.0, min(1.0, y))
        a.look_until = now + 2.5

    def blink(self, now: float) -> float:
        duration = 0.3 if self.a.reaction == "slow_blink" else 0.18
        return blink_factor(now - self.a.blink_at, duration)

    def step(self, state: FaceState, level: float, now: float, dt: float) -> Anim:
        a = self.a
        self._cues(state, now)
        reaction = REACTIONS.get(a.reaction) if a.reaction else None
        since = now - a.reaction_at
        if reaction and since >= reaction.duration:
            a.reaction, reaction = None, None
        if state.phase is Phase.PAUSED:
            base = "standby"
        elif state.phase is Phase.IDLE:
            base = "idle"
        else:
            base = state.expression if state.expression in POSES else "neutral"
        a.standby = base == "standby"
        target = dict(POSES[base])
        a.mood = self._mood(state, base, now)
        if a.mood:
            fade = max(0.0, min(1.0, MOOD_HOLD - (now - state.mood_at)))
            mood = MOODS[a.mood]
            target = {k: target[k] + (mood[k] - target[k]) * fade for k in POSE_KEYS}
        elif base == "thinking":
            self._think(target, now)
        if reaction:
            target.update(reaction.pose)
        flash = 0.22 * pulse(now - a.brow_at, 0.5)
        target["brow_l"] += flash
        target["brow_r"] += flash
        if a.standby:
            target["glow"] = 0.55 + 0.15 * math.sin(now * 1.2)
        a.talk = approach(a.talk, min(1.0, level * 7.0), dt, 25)
        self._speech(now)
        self._mouth(dt, now)
        for key in POSE_KEYS:
            a.pose[key] = approach(a.pose[key], target[key], dt, 4 if key == "tilt" else 10)
        self._gaze(state, base, now, dt)
        self._blinks(now, state.listening)
        self._tricks(base, now)
        self._listen(state, now)
        breath = math.sin(now * 1.2) * 1.5
        nod = head_nod(since, reaction.duration, reaction.nod) if reaction else 0.0
        bob = a.talk * 1.8 * math.sin(now * 3.7)
        sway = a.talk * 1.5 * math.sin(now * 1.3)
        a.head_x = approach(a.head_x, a.gaze_x * 6.0 + sway, dt, 5)
        a.head_y = breath + nod + bob
        return a

    @staticmethod
    def _mood(state: FaceState, base: str, now: float) -> str:
        if base in ("idle", "standby") or state.mood not in MOODS:
            return ""
        return state.mood if 0.0 <= now - state.mood_at < MOOD_HOLD else ""

    def _think(self, target: dict[str, float], now: float) -> None:
        a = self.a
        if now >= a.think_at:
            options = [p for p in THINK_LOOKS if p != (a.think_x, a.think_y)]
            a.think_x, a.think_y = self._rng.choice(options)
            a.think_at = now + self._rng.uniform(1.2, 2.8)
            a.think_until = now + self._rng.uniform(*ASIDE_S)
            if self._rng.random() < 0.35:
                a.blink_at = now
        side = 1.0 if a.think_x > 0 else -1.0
        up = a.think_y < 0
        target["brow_l"] = 0.5 if side < 0 and up else 0.05
        target["brow_r"] = 0.5 if side > 0 and up else 0.05
        target["tilt"] = -0.18 * side + 0.05 * math.sin(now * 0.8)
        target["skew"] = 0.55 * side
        target["squeeze"] = 0.3 + 0.15 * math.sin(now * 1.7)
        target["lid"] = 0.12 if up else 0.3

    def _blink_now(self, now: float) -> None:
        a = self.a
        if a.standby or now - a.blink_at < 0.8:
            return
        a.blink_at = now
        a.next_blink = max(a.next_blink, now + self._rng.uniform(2.0, 4.0))

    def _speech(self, now: float) -> None:
        a = self.a
        if a.talk > 0.08:
            a.loud_at = now
        speaking = now - a.loud_at < 0.3
        if speaking == a.speaking:
            return
        a.speaking = speaking
        if not speaking:
            a.quiet_at = now
            if self._rng.random() < 0.45:
                self._blink_now(now)
        elif now - a.quiet_at > 1.2 and self._rng.random() < 0.5:
            a.avert_x = self._rng.choice((-1, 1)) * self._rng.uniform(0.25, 0.4)
            a.avert_y = self._rng.uniform(-0.2, -0.05)
            a.avert_until = now + self._rng.uniform(*ASIDE_S)

    def _listen(self, state: FaceState, now: float) -> None:
        a = self.a
        if not (state.listening and state.user_talking):
            a.next_listen_nod = now + 3.0
        elif a.reaction is None and now >= a.next_listen_nod:
            self.react("listen_nod" if self._rng.random() < 0.75 else "slow_blink", now)
            a.next_listen_nod = now + self._rng.uniform(3.5, 7.0)

    def _mouth(self, dt: float, now: float) -> None:
        a = self.a
        target = 0.0
        if a.talk > 0.04:
            a.syl_phase += dt * a.syl_rate * 2 * math.pi
            if a.syl_phase >= 2 * math.pi:
                a.syl_phase -= 2 * math.pi
                a.syl_rate = self._rng.uniform(4.5, 7.5)
                if a.talk > 0.35 and now - a.brow_at > 1.5 and self._rng.random() < 0.12:
                    a.brow_at = now
            syllable = max(0.0, math.sin(a.syl_phase)) ** 0.8
            target = min(1.0, 0.35 + 0.9 * a.talk) * (0.12 + 0.88 * syllable)
        else:
            a.syl_phase = 0.0
        a.mouth_open = approach(a.mouth_open, target, dt, 30)

    def _cues(self, state: FaceState, now: float) -> None:
        if state.cue_at > self._seen_cue:
            self._seen_cue = state.cue_at
            if state.cue and now - state.cue_at < 2.0:
                self.react(state.cue, now)
        if state.nod_at > self._seen_nod:
            self._seen_nod = state.nod_at
            if now - state.nod_at < 2.0:
                self.react("nod", now)

    def _gaze(self, state: FaceState, base: str, now: float, dt: float) -> None:
        a = self.a
        since = now - a.reaction_at
        if a.reaction == "glance":
            a.target_gx, a.target_gy = 0.9, 0.3
        elif a.reaction == "scan":
            a.target_gx = 0.7 * math.sin(since / 2.4 * 2 * math.pi)
            a.target_gy = 0.0
        elif now < a.avert_until:
            a.target_gx, a.target_gy = a.avert_x, a.avert_y
        elif base == "thinking" and not a.mood and now < a.think_until:
            a.target_gx = a.think_x + 0.06 * math.sin(now * 0.9)
            a.target_gy = a.think_y
        elif now < a.look_until:
            a.target_gx, a.target_gy = a.look_x, a.look_y
        elif base == "standby":
            a.target_gx, a.target_gy = 0.0, 0.3
        elif base == "thinking" and not a.mood:
            a.target_gx = a.think_x + 0.06 * math.sin(now * 0.9)
            a.target_gy = a.think_y
        elif a.mood == "skeptical":
            a.target_gx, a.target_gy = 0.25, 0.05
        elif a.mood == "concerned":
            a.target_gx, a.target_gy = 0.0, 0.25
        elif state.listening:
            a.target_gx = 0.04 * math.sin(now * 0.5)
            a.target_gy = 0.0
        elif now >= a.next_saccade:
            wide = 0.45 if base == "idle" else 0.22
            gx = self._rng.uniform(-wide, wide)
            if abs(gx - a.gaze_x) > 0.3 and self._rng.random() < 0.4:
                self._blink_now(now)
            a.target_gx = gx
            a.target_gy = self._rng.uniform(-0.15, 0.15)
            a.next_saccade = now + self._rng.uniform(1.5, 4.0)
        if now >= a.next_micro:
            a.micro_x = self._rng.uniform(-0.035, 0.035)
            a.micro_y = self._rng.uniform(-0.03, 0.03)
            a.next_micro = now + self._rng.uniform(0.3, 1.0)
        a.gaze_x = approach(a.gaze_x, a.target_gx + a.micro_x, dt, 12)
        a.gaze_y = approach(a.gaze_y, a.target_gy + a.micro_y, dt, 12)

    def _blinks(self, now: float, listening: bool) -> None:
        a = self.a
        if a.standby or now < a.next_blink:
            return
        a.blink_at = now
        if not a.double_blink and self._rng.random() < 0.12:
            a.double_blink = True
            a.next_blink = now + 0.3
        else:
            a.double_blink = False
            a.next_blink = now + self._rng.uniform(*(3.5, 7.0) if listening else (2.8, 6.0))

    def _tricks(self, base: str, now: float) -> None:
        a = self.a
        if base != "idle":
            a.next_trick = max(a.next_trick, now + 5.0)
            return
        if a.reaction is None and now >= a.next_trick:
            self.react(self._rng.choice(IDLE_TRICKS), now)
            a.next_trick = now + self._rng.uniform(6.0, 12.0)
