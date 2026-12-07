from __future__ import annotations

import logging
import queue
import threading
import time

from ibot.body.motion import GESTURES, Joint, Pose, load_joints, trajectory
from ibot.body.pca9685 import PCA9685
from ibot.bus import Bus
from ibot.config import BodyConfig
from ibot.messages import Gesture

log = logging.getLogger(__name__)

RATE_HZ = 30.0


class SimBody:
    def __init__(self, bus: Bus) -> None:
        bus.subscribe(Gesture, self._on_gesture, name="sim-body")

    def _on_gesture(self, msg: Gesture) -> None:
        log.info("gesture %s", msg.name)

    def close(self) -> None:
        pass


class ServoBody:
    def __init__(self, bus: Bus, joints: dict[str, Joint], driver: PCA9685) -> None:
        self._joints = joints
        self._driver = driver
        self._pose: Pose = {name: 0.0 for name in joints}
        self._gestures: queue.Queue[str | None] = queue.Queue(maxsize=4)
        self._thread = threading.Thread(target=self._run, name="body", daemon=True)
        self._soft_start()
        self._thread.start()
        bus.subscribe(Gesture, self._on_gesture, name="servo-body")

    def _soft_start(self) -> None:
        for joint in self._joints.values():
            self._driver.set_ticks(joint.channel, joint.center)
            time.sleep(0.25)

    def _on_gesture(self, msg: Gesture) -> None:
        if msg.name not in GESTURES:
            return
        try:
            self._gestures.put_nowait(msg.name)
        except queue.Full:
            log.debug("body busy; dropped %s", msg.name)

    def _run(self) -> None:
        while True:
            name = self._gestures.get()
            if name is None:
                return
            try:
                self._play(name)
            except OSError:
                log.exception("servo write failed during %s", name)

    def _play(self, name: str) -> None:
        period = 1.0 / RATE_HZ
        deadline = time.monotonic()
        for pose in trajectory(GESTURES[name], self._pose, RATE_HZ):
            for joint_name, value in pose.items():
                if abs(value - self._pose[joint_name]) > 1e-4:
                    joint = self._joints[joint_name]
                    self._driver.set_ticks(joint.channel, joint.ticks(value))
            self._pose = pose
            deadline += period
            time.sleep(max(0.0, deadline - time.monotonic()))

    def close(self) -> None:
        while True:
            try:
                self._gestures.get_nowait()
            except queue.Empty:
                break
        self._gestures.put(None)
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            log.error("body thread still moving; releasing the servos without homing")
        else:
            try:
                self._play("home")
            except OSError:
                log.exception("could not home the servos")
        self._driver.close()


def make_body(bus: Bus, kind: str, cfg: BodyConfig) -> SimBody | ServoBody | None:
    if kind == "none":
        return None
    if kind == "pca9685":
        try:
            joints = load_joints(cfg.calibration)
            driver = PCA9685(cfg.i2c_bus, cfg.address, cfg.frequency_hz)
            try:
                return ServoBody(bus, joints, driver)
            except BaseException:
                driver.close()
                raise
        except (ValueError, OSError, ImportError) as e:
            log.warning("servos disabled (%s); using the simulated body", e)
    return SimBody(bus)
