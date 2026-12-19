from __future__ import annotations

import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

Pose = dict[str, float]
Keyframe = tuple[float, Mapping[str, float]]

LIMIT = 0.95
MIN_JERK_PEAK = 1.875


class CalibrationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Joint:
    name: str
    channel: int
    min: int
    center: int
    max: int

    def __post_init__(self) -> None:
        if not 0 <= self.channel <= 15:
            raise CalibrationError(f"{self.name}: channel must be 0–15, got {self.channel}")
        if not 0 < self.min <= self.center <= self.max < 4096:
            raise CalibrationError(f"{self.name}: need 0 < min <= center <= max < 4096")

    def ticks(self, value: float) -> int:
        v = max(-LIMIT, min(LIMIT, value))
        span = (self.center - self.min) if v <= 0 else (self.max - self.center)
        return max(self.min, min(self.max, round(self.center + v * span)))


def load_joints(path: Path) -> dict[str, Joint]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CalibrationError(f"calibration file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise CalibrationError(f"{path}: {e}") from None
    if data.get("calibrated") is not True:
        raise CalibrationError(f"{path}: set calibrated = true after checking every joint")
    joints = data.get("joints")
    if not isinstance(joints, dict) or not joints:
        raise CalibrationError(f"{path}: no [joints.*] tables")
    out = {}
    for name, j in joints.items():
        try:
            out[name] = Joint(
                name, int(j["channel"]), int(j["min"]), int(j["center"]), int(j["max"])
            )
        except (KeyError, TypeError, ValueError) as e:
            raise CalibrationError(f"{path}: joints.{name}: {e}") from None
    channels = [j.channel for j in out.values()]
    if len(set(channels)) != len(channels):
        raise CalibrationError(f"{path}: two joints share a channel")
    return out


def min_jerk(s: float) -> float:
    s = max(0.0, min(1.0, s))
    return s * s * s * (10 - 15 * s + 6 * s * s)


def trajectory(
    keyframes: Sequence[Keyframe],
    start: Mapping[str, float],
    rate_hz: float = 30.0,
    max_speed: float = 2.5,
) -> Iterator[Pose]:
    pose = dict(start)
    segments: dict[str, list[tuple[float, float, float, float]]] = {}
    last_t = {name: 0.0 for name in start}
    last_v = dict(start)
    written = end = 0.0
    for t, targets in sorted(keyframes, key=lambda k: k[0]):
        moves = {n: max(-LIMIT, min(LIMIT, v)) for n, v in targets.items() if n in pose}
        at = end + (t - written)
        for name, v in moves.items():
            at = max(at, last_t[name] + MIN_JERK_PEAK * abs(v - last_v[name]) / max_speed)
        for name, v in moves.items():
            segments.setdefault(name, []).append((last_t[name], at, last_v[name], v))
            last_t[name], last_v[name] = at, v
        written, end = t, at
    steps = round(end * rate_hz)
    dt = 1.0 / rate_hz
    final = {name: segs[-1][3] for name, segs in segments.items()}
    extra = round(2 * LIMIT / (max_speed * dt)) + 1
    for i in range(1, steps + extra + 1):
        if i > steps and all(abs(pose[n] - v) < 1e-6 for n, v in final.items()):
            return
        now = i * dt
        target = dict(pose)
        for name, segs in segments.items():
            target[name] = _value_at(segs, now)
        for name, v in target.items():
            step = max_speed * dt
            pose[name] = pose[name] + max(-step, min(step, v - pose[name]))
        yield dict(pose)


def _value_at(segments: Sequence[tuple[float, float, float, float]], now: float) -> float:
    for t0, t1, v0, v1 in segments:
        if now <= t1:
            s = 1.0 if t1 <= t0 else (now - t0) / (t1 - t0)
            return v0 + (v1 - v0) * min_jerk(s)
    return segments[-1][3]


GESTURES: dict[str, list[Keyframe]] = {
    "home": [
        (
            1.0,
            {
                "neck": 0.0,
                "torso": 0.0,
                "left_shoulder": 0.0,
                "right_shoulder": 0.0,
                "left_elbow": 0.0,
                "right_elbow": 0.0,
            },
        ),
    ],
    "wave": [
        (1.0, {"right_shoulder": 0.7, "right_elbow": 0.0}),
        (1.5, {"right_elbow": -0.5}),
        (2.0, {"right_elbow": 0.5}),
        (2.5, {"right_elbow": -0.5}),
        (3.0, {"right_elbow": 0.5}),
        (3.5, {"right_elbow": 0.0}),
        (4.5, {"right_shoulder": 0.0}),
    ],
    "nod": [
        (0.45, {"right_elbow": 0.3}),
        (1.0, {"right_elbow": 0.0}),
    ],
    "ask": [
        (
            0.7,
            {"right_shoulder": 0.3, "left_shoulder": -0.3, "right_elbow": 0.4, "left_elbow": -0.4},
        ),
        (1.4, {"right_shoulder": 0.3, "left_shoulder": -0.3}),
        (
            2.2,
            {"right_shoulder": 0.0, "left_shoulder": 0.0, "right_elbow": 0.0, "left_elbow": 0.0},
        ),
    ],
    "idle_look_left": [(1.5, {"neck": -0.2}), (3.5, {"neck": -0.2}), (5.0, {"neck": 0.0})],
    "idle_look_right": [(1.5, {"neck": 0.2}), (3.5, {"neck": 0.2}), (5.0, {"neck": 0.0})],
    "idle_shift_left": [(2.0, {"torso": -0.12}), (4.0, {"torso": -0.12}), (6.0, {"torso": 0.0})],
    "idle_shift_right": [(2.0, {"torso": 0.12}), (4.0, {"torso": 0.12}), (6.0, {"torso": 0.0})],
}

GESTURES.update(
    {
        "talk_open": [
            (
                1.2,
                {
                    "right_shoulder": 0.2,
                    "left_shoulder": -0.2,
                    "right_elbow": 0.3,
                    "left_elbow": -0.3,
                },
            ),
            (2.2, {"right_elbow": 0.3, "left_elbow": -0.3}),
            (
                3.4,
                {
                    "right_shoulder": 0.0,
                    "left_shoulder": 0.0,
                    "right_elbow": 0.0,
                    "left_elbow": 0.0,
                },
            ),
        ],
        "talk_right": [
            (1.0, {"right_shoulder": 0.25, "right_elbow": 0.35}),
            (1.8, {"right_elbow": 0.15}),
            (2.5, {"right_elbow": 0.35}),
            (3.6, {"right_shoulder": 0.0, "right_elbow": 0.0}),
        ],
        "talk_left": [
            (1.0, {"left_shoulder": -0.25, "left_elbow": -0.35}),
            (2.0, {"left_elbow": -0.35}),
            (3.2, {"left_shoulder": 0.0, "left_elbow": 0.0}),
        ],
        "talk_beat": [
            (0.7, {"right_elbow": 0.25}),
            (1.4, {"right_elbow": 0.05}),
            (2.1, {"right_elbow": 0.25}),
            (3.0, {"right_elbow": 0.0}),
        ],
        "listen_settle": [
            (2.0, {"right_elbow": 0.08, "left_elbow": -0.08}),
            (4.0, {"right_elbow": 0.08, "left_elbow": -0.08}),
            (6.0, {"right_elbow": 0.0, "left_elbow": 0.0}),
        ],
        "listen_hand": [
            (2.0, {"right_elbow": 0.12}),
            (4.5, {"right_elbow": 0.12}),
            (6.5, {"right_elbow": 0.0}),
        ],
        "idle_arms": [
            (2.0, {"right_elbow": 0.15, "left_elbow": -0.15}),
            (4.0, {"right_elbow": 0.0, "left_elbow": 0.0}),
        ],
    }
)

IDLE = ("idle_look_left", "idle_look_right", "idle_shift_left", "idle_shift_right", "idle_arms")
TALK = ("talk_open", "talk_right", "talk_left", "talk_beat")
LISTEN = ("listen_settle", "listen_hand")
AMBIENT = frozenset(IDLE + TALK + LISTEN)
GENTLE = 1.0
LISTEN_SPEED = 0.5
SPEEDS = {"wave": 2.5, "nod": 1.5, **dict.fromkeys(LISTEN, LISTEN_SPEED)}


def moves_head(name: str) -> bool:
    return any({"neck", "torso"} & set(targets) for _, targets in GESTURES[name])
