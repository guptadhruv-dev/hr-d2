from __future__ import annotations

import contextlib
import logging
import queue
import random
import threading
import time
from collections.abc import Callable, Iterator
from typing import Protocol

from ibot.body.follow import Follower
from ibot.body.motion import (
    AMBIENT,
    GENTLE,
    GESTURES,
    IDLE,
    LISTEN,
    SPEEDS,
    TALK,
    Joint,
    Pose,
    load_joints,
    moves_head,
    trajectory,
)
from ibot.body.pca9685 import PCA9685
from ibot.bus import Bus
from ibot.config import BodyConfig
from ibot.messages import (
    Gesture,
    HeadTurned,
    Listen,
    PersonSeen,
    Phase,
    PhaseChanged,
    SpeechFinished,
    SpeechStarted,
    StopListening,
    UserTurnEnded,
)

log = logging.getLogger(__name__)

RATE_HZ = 30.0
CHECK_S = 2.0
MAX_DT = 0.2
SOFT_START_S = 0.25
ERROR_LOG_S = 10.0
RETRY_S = (1.0, 2.0, 4.0)
HEALTHY_S = 60.0
MODES = {
    "speaking": (TALK, (1.0, 2.5), (2.0, 4.5)),
    "listening": (LISTEN, (6.0, 12.0), (12.0, 24.0)),
    "idle": (IDLE, (1.0, 2.5), (6.0, 14.0)),
}


class Driver(Protocol):
    def set_ticks(self, channel: int, off: int) -> None: ...

    def close(self) -> None: ...


class SimBody:
    def __init__(self, bus: Bus) -> None:
        bus.subscribe(Gesture, self._on_gesture, name="sim-body")

    def _on_gesture(self, msg: Gesture) -> None:
        log.info("gesture %s", msg.name)

    def close(self) -> None:
        pass


class ServoBody:
    def __init__(
        self,
        bus: Bus,
        joints: dict[str, Joint],
        driver: Driver,
        follower: Follower | None = None,
        reopen: Callable[[], Driver] | None = None,
    ) -> None:
        self._bus = bus
        self._joints = joints
        self._driver = driver
        self._follower = follower
        self._reopen = reopen
        self._base: Pose = {name: 0.0 for name in joints}
        self._pose: Pose = dict(self._base)
        self._written: dict[str, int] = {}
        self._head_x = 0.0
        self._error_at = -1e9
        self._errors = 0
        self._speaking = False
        self._listening = False
        self._stop = threading.Event()
        self._gestures: queue.Queue[str] = queue.Queue(maxsize=4)
        self._thread = threading.Thread(target=self._run, name="body", daemon=True)
        self._thread.start()
        bus.subscribe(Gesture, self._on_gesture, name="servo-body")
        if follower is not None:
            bus.subscribe(PersonSeen, self._on_person, name="servo-follow")
        bus.subscribe(SpeechStarted, lambda _: self._set(speaking=True), name="body-speak")
        bus.subscribe(SpeechFinished, lambda _: self._set(speaking=False), name="body-quiet")
        bus.subscribe(Listen, lambda _: self._set(listening=True), name="body-listen")
        bus.subscribe(StopListening, lambda _: self._set(listening=False), name="body-unlisten")
        bus.subscribe(UserTurnEnded, lambda _: self._set(listening=False), name="body-turn")
        bus.subscribe(PhaseChanged, self._on_phase, name="body-phase")

    def _set(self, *, speaking: bool | None = None, listening: bool | None = None) -> None:
        if speaking is not None:
            self._speaking = speaking
        if listening is not None:
            self._listening = listening

    def _on_phase(self, msg: PhaseChanged) -> None:
        if msg.new in (Phase.IDLE, Phase.DONE):
            self._set(speaking=False, listening=False)

    def _on_gesture(self, msg: Gesture) -> None:
        if msg.name not in GESTURES:
            return
        try:
            self._gestures.put_nowait(msg.name)
        except queue.Full:
            log.debug("body busy; dropped %s", msg.name)

    def _on_person(self, msg: PersonSeen) -> None:
        if self._follower is not None:
            self._follower.see(msg.x, time.monotonic())

    def _take(self) -> str:
        try:
            return self._gestures.get_nowait()
        except queue.Empty:
            return ""

    def _mode(self) -> str:
        if self._speaking:
            return "speaking"
        return "listening" if self._listening else "idle"

    def _motion(self, name: str) -> Iterator[Pose]:
        return trajectory(GESTURES[name], self._base, RATE_HZ, SPEEDS.get(name, GENTLE))

    def _run(self) -> None:
        failures = 0
        reopen = False
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                if reopen:
                    self._reopen_driver()
                self._soft_start()
                self._loop()
                return
            except Exception:
                if time.monotonic() - started >= HEALTHY_S:
                    failures = 0
                failures += 1
                log.exception("body motion failed (%d of %d)", failures, len(RETRY_S) + 1)
                self._publish_head(0.0)
                if failures > len(RETRY_S):
                    log.error(
                        "servos stopped after %d failures and hold still; "
                        "the interview carries on without body motion",
                        failures,
                    )
                    return
                if self._stop.wait(RETRY_S[failures - 1]):
                    return
                reopen = True

    def _check_driver(self) -> None:
        healthy = getattr(self._driver, "healthy", None)
        if healthy is not None and not healthy():
            raise RuntimeError("the servo board was reset (asleep or wrong frequency)")

    def _reopen_driver(self) -> None:
        if self._reopen is None:
            return
        with contextlib.suppress(Exception):
            self._driver.close()
        self._driver = self._reopen()
        log.info("servo driver re-opened")

    def _soft_start(self) -> None:
        self._written.clear()
        self._base = {name: 0.0 for name in self._joints}
        if self._follower is not None:
            self._follower.reset()
        for joint in self._joints.values():
            if self._stop.is_set():
                return
            self._driver.set_ticks(joint.channel, joint.center)
            self._written[joint.name] = joint.center
            self._pose[joint.name] = 0.0
            self._stop.wait(SOFT_START_S)

    def _loop(self) -> None:
        rng = random.Random()
        period = 1.0 / RATE_HZ
        motion: Iterator[Pose] | None = None
        playing = ""
        mode = ""
        next_ambient = 0.0
        last = time.monotonic()
        deadline = last
        following = False
        checked = last
        while not self._stop.is_set():
            now = time.monotonic()
            dt, last = min(MAX_DT, now - last), now
            if now - checked >= CHECK_S:
                checked = now
                self._check_driver()
            if self._follower is not None and self._follower.tracking(now) != following:
                following = not following
                log.info(
                    "following a person" if following else "nobody in view; head back to centre"
                )
            if self._mode() != mode:
                mode = self._mode()
                next_ambient = now + rng.uniform(*MODES[mode][1])
            if motion is None or playing in AMBIENT:
                name = self._take()
                if name:
                    motion, playing = self._motion(name), name
                elif motion is None and now >= next_ambient:
                    pool, _, gap = MODES[mode]
                    next_ambient = now + rng.uniform(*gap)
                    choices = [g for g in pool if not (following and moves_head(g))]
                    if choices:
                        playing = rng.choice(choices)
                        motion = self._motion(playing)
            if motion is not None:
                pose = next(motion, None)
                if pose is None:
                    motion, playing = None, ""
                    next_ambient = now + rng.uniform(*MODES[mode][2])
                else:
                    self._base = pose
            offsets = self._follower.step(now, dt) if self._follower is not None else {}
            self._write({n: v + offsets.get(n, 0.0) for n, v in self._base.items()}, now)
            self._report_head()
            deadline += period
            delay = deadline - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            else:
                deadline = time.monotonic()

    def _write(self, pose: Pose, now: float) -> None:
        for name, value in pose.items():
            joint = self._joints[name]
            ticks = joint.ticks(value)
            if self._written.get(name) != ticks:
                try:
                    self._driver.set_ticks(joint.channel, ticks)
                except OSError:
                    self._failed(name, now)
                    continue
                self._written[name] = ticks
            self._pose[name] = value

    def _failed(self, name: str, now: float) -> None:
        self._errors += 1
        if now - self._error_at < ERROR_LOG_S:
            return
        if self._errors > 1:
            log.exception(
                "servo write failed on %s (%d failed writes since the last report)",
                name,
                self._errors,
            )
        else:
            log.exception("servo write failed on %s", name)
        self._error_at = now
        self._errors = 0

    def _report_head(self) -> None:
        if self._follower is None:
            return
        head = self._follower.head_x(self._pose.get("neck", 0.0))
        if abs(head - self._head_x) < 0.02 and (head != 0.0 or self._head_x == 0.0):
            return
        self._publish_head(head)

    def _publish_head(self, head: float) -> None:
        self._head_x = head
        with contextlib.suppress(RuntimeError):
            self._bus.publish_threadsafe(HeadTurned(head))

    def _home(self) -> None:
        period = 1.0 / RATE_HZ
        for pose in trajectory(GESTURES["home"], self._pose, RATE_HZ, GENTLE):
            self._write(pose, time.monotonic())
            time.sleep(period)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            log.error("body thread still moving; releasing the servos without homing")
        else:
            try:
                self._home()
            except Exception:
                log.exception("could not home the servos")
        try:
            self._driver.close()
        except Exception:
            log.exception("could not release the servos")


def make_body(bus: Bus, kind: str, cfg: BodyConfig) -> SimBody | ServoBody | None:
    if kind == "none":
        return None
    if kind == "pca9685":
        try:
            joints = load_joints(cfg.calibration)
            driver = PCA9685(cfg.i2c_bus, cfg.address, cfg.frequency_hz)
            follower = Follower(cfg.neck_gain, cfg.torso_speed) if cfg.follow else None
            try:
                return ServoBody(
                    bus,
                    joints,
                    driver,
                    follower,
                    lambda: PCA9685(cfg.i2c_bus, cfg.address, cfg.frequency_hz),
                )
            except BaseException:
                driver.close()
                raise
        except (ValueError, OSError, ImportError) as e:
            log.warning("servos disabled (%s); using the simulated body", e)
    return SimBody(bus)
