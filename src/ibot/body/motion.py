from __future__ import annotations

import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

Pose = dict[str, float]
Keyframe = tuple[float, Mapping[str, float]]

LIMIT = 0.95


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
    for t, targets in sorted(keyframes, key=lambda k: k[0]):
        for name, value in targets.items():
            if name not in pose:
                continue
            v = max(-LIMIT, min(LIMIT, value))
            segments.setdefault(name, []).append((last_t[name], t, last_v[name], v))
            last_t[name], last_v[name] = t, v
    end = max((k[0] for k in keyframes), default=0.0)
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
        (0.5, {"right_shoulder": 0.8, "right_elbow": 0.0}),
        (0.75, {"right_elbow": -0.8}),
        (1.0, {"right_elbow": 0.8}),
        (1.25, {"right_elbow": -0.8}),
        (1.5, {"right_elbow": 0.8}),
        (1.8, {"right_elbow": 0.0}),
        (2.4, {"right_shoulder": 0.0}),
    ],
}
