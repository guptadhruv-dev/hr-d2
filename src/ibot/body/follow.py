from __future__ import annotations

import logging
import math

from ibot.body.motion import LIMIT

log = logging.getLogger(__name__)

DEAD_ZONE = 0.35
DEAD_BAND = 0.05
EDGE = 0.6
CENTERED = 0.25
TORSO_SLOW = 0.15
FRESH_S = 0.35
NECK_DELAY_S = 0.2
TORSO_DELAY_S = 1.5
RETURN_S = 6.0
SMOOTH_S = 0.15
AIM_S = 0.4
RATE_S = 0.25
LEAD_S = 0.45
MAX_RATE = 3.0
HOLD = 0.03
SETTLE = 0.001
GAIN = 3.0
NECK_SPEED = 0.8
NECK_ACCEL = 2.5
TORSO_ACCEL = 0.6
BRAKE = 3.0
HOME_SPEED = 0.3
GUARD_S = 1.5
GUARD_GROW = 0.03
GUARD_PROOF = 0.08
GUARD_MOVING = 0.3
MAX_DT = 0.2


class Axis:
    def __init__(self, speed: float, accel: float) -> None:
        self.speed = speed
        self.accel = accel
        self.pos = 0.0
        self.vel = 0.0

    def drive(self, velocity: float, dt: float, accel: float | None = None) -> None:
        if accel is None:
            slowing = velocity * self.vel <= 0 or abs(velocity) < abs(self.vel)
            accel = self.accel * (BRAKE if slowing else 1.0)
        step = accel * dt
        self.vel += max(-step, min(step, velocity - self.vel))
        pos = self.pos + self.vel * dt
        if abs(pos) >= LIMIT:
            pos, self.vel = math.copysign(LIMIT, pos), 0.0
        self.pos = pos

    def seek(self, target: float, dt: float, speed: float | None = None) -> None:
        target = max(-LIMIT, min(LIMIT, target))
        error = target - self.pos
        if abs(error) < SETTLE and abs(self.vel) <= self.accel * dt:
            self.pos, self.vel = target, 0.0
            return
        top = self.speed if speed is None else speed
        limit = min(top, GAIN * abs(error), math.sqrt(2.0 * self.accel * abs(error)))
        self.drive(math.copysign(limit, error), dt)

    def stop(self, dt: float) -> None:
        self.drive(0.0, dt)

    def reset(self) -> None:
        self.pos = self.vel = 0.0


class Follower:
    def __init__(self, neck_gain: float, torso_speed: float) -> None:
        self.neck_gain = neck_gain
        self.torso_speed = torso_speed
        self.torso_enabled = torso_speed != 0.0
        self._neck = Axis(NECK_SPEED, NECK_ACCEL)
        self._torso = Axis(abs(torso_speed), TORSO_ACCEL)
        self._seen: tuple[float, float] | None = None
        self._fresh = False
        self._x = 0.0
        self._sample: tuple[float, float] | None = None
        self._rate = 0.0
        self._neck_target = 0.0
        self._aim = 0.0
        self._out_since: float | None = None
        self._edge_since: float | None = None
        self._edge_side = 0.0
        self._turning = False
        self._guard_ref: float | None = None
        self._guard_s = 0.0

    @property
    def neck(self) -> float:
        return self._neck.pos

    @property
    def torso(self) -> float:
        return self._torso.pos

    def see(self, x: float, now: float) -> None:
        self._seen = (max(-1.0, min(1.0, float(x))), now)

    def tracking(self, now: float) -> bool:
        seen = self._seen
        return seen is not None and now - seen[1] < RETURN_S

    def reset(self) -> None:
        self._neck.reset()
        self._torso.reset()
        self._fresh = False
        self._neck_target = self._aim = 0.0
        self._lose()

    def step(self, now: float, dt: float) -> dict[str, float]:
        dt = max(0.0, min(MAX_DT, dt))
        seen = self._seen
        age = math.inf if seen is None else now - seen[1]
        if seen is not None and age < FRESH_S:
            self._measure(*seen)
            self._follow(seen[0], now, dt)
        else:
            if self._fresh:
                self._fresh = False
                self._lose()
            if age >= RETURN_S:
                self._neck_target = self._aim = 0.0
                self._neck.seek(0.0, dt, HOME_SPEED)
                self._torso.seek(0.0, dt, min(HOME_SPEED, abs(self.torso_speed)))
            else:
                self._neck_target = self._aim = self._neck.pos
                self._neck.stop(dt)
                self._torso.stop(dt)
        return {"neck": self._neck.pos, "torso": self._torso.pos}

    def head_x(self, neck: float) -> float:
        return neck / self.neck_gain if self.neck_gain else 0.0

    def _lose(self) -> None:
        self._sample = None
        self._rate = 0.0
        self._out_since = None
        self._edge_since = None
        self._turning = False
        self._guard_ref = None

    def _measure(self, x: float, at: float) -> None:
        last = self._sample
        if last is not None and at - last[1] > 1e-3:
            gap = at - last[1]
            rate = max(-MAX_RATE, min(MAX_RATE, (x - last[0]) / gap))
            self._rate += (rate - self._rate) * min(1.0, gap / RATE_S)
        if last is None or at != last[1]:
            self._sample = (x, at)

    def _follow(self, raw: float, now: float, dt: float) -> None:
        if self._fresh:
            self._x += (raw - self._x) * min(1.0, dt / SMOOTH_S)
        else:
            self._fresh, self._x = True, raw
        x = self._x
        self._aim_neck(x, now, dt)
        if self.torso_enabled:
            self._turn_torso(x, now, dt)
        else:
            self._torso.seek(0.0, dt, min(HOME_SPEED, abs(self.torso_speed)))

    def _aim_neck(self, x: float, now: float, dt: float) -> None:
        distance = abs(x)
        if distance > DEAD_ZONE:
            if self._out_since is None:
                self._out_since = now
        elif distance < DEAD_ZONE - DEAD_BAND:
            self._out_since = None
        if self._out_since is None:
            self._neck_target = self._aim = 0.0
        elif now - self._out_since >= NECK_DELAY_S:
            excess = max(0.0, distance - DEAD_ZONE) / (1.0 - DEAD_ZONE)
            want = max(-LIMIT, min(LIMIT, self.neck_gain * math.copysign(excess, x)))
            self._aim += (want - self._aim) * min(1.0, dt / AIM_S)
            if abs(self._aim - self._neck_target) >= HOLD:
                self._neck_target = self._aim
        self._neck.seek(self._neck_target, dt)

    def _turn_torso(self, x: float, now: float, dt: float) -> None:
        side = 1.0 if x > 0 else -1.0
        if abs(x) < CENTERED or side != self._edge_side:
            self._turning = False
        if abs(x) > EDGE:
            if self._edge_since is None or self._edge_side != side:
                self._edge_since, self._edge_side = now, side
        else:
            self._edge_since = None
        if self._edge_since is not None and now - self._edge_since >= TORSO_DELAY_S:
            self._turning = True
        velocity = 0.0
        if self._turning:
            lead = side * (x + LEAD_S * self._rate)
            share = (lead - TORSO_SLOW) / (EDGE - TORSO_SLOW)
            velocity = self.torso_speed * side * max(0.0, min(1.0, share))
        self._torso.drive(velocity, dt)
        self._guard(abs(x), side, dt)

    def _guard(self, distance: float, side: float, dt: float) -> None:
        vel = self._torso.vel
        moving = vel * self.torso_speed * side > 0 and abs(vel) >= GUARD_MOVING * abs(
            self.torso_speed
        )
        if not moving:
            self._guard_ref = None
            return
        if self._guard_ref is None:
            self._guard_ref = distance
        elif distance <= self._guard_ref - GUARD_PROOF:
            self._guard_ref, self._guard_s = distance, 0.0
        elif distance >= self._guard_ref + GUARD_GROW:
            self._guard_s += dt
        if self._guard_s >= GUARD_S:
            self.torso_enabled = False
            self._turning = False
            log.warning(
                "the torso turned away from the person for %.1f s, so torso following is off "
                "until restart: flip the sign of [body] torso_speed (now %g) in config/local.toml",
                self._guard_s,
                self.torso_speed,
            )
