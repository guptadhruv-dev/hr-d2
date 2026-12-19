from __future__ import annotations

import asyncio
import itertools
import logging
import random
import threading
import time
from collections import deque

import pytest

from ibot.body import body as body_module
from ibot.body.body import ServoBody
from ibot.body.follow import (
    BRAKE,
    CENTERED,
    DEAD_ZONE,
    FRESH_S,
    NECK_ACCEL,
    NECK_DELAY_S,
    RETURN_S,
    TORSO_ACCEL,
    TORSO_DELAY_S,
    Follower,
)
from ibot.body.motion import Joint
from ibot.bus import Bus
from ibot.messages import HeadTurned, PersonSeen

DT = 1 / 30
NECK = Joint("neck", 12, 200, 275, 350)
TORSO = Joint("torso", 13, 200, 300, 400)


def run(follower: Follower, x: float | None, seconds: float, start: float = 0.0) -> float:
    now = start
    while now < start + seconds:
        if x is not None:
            follower.see(x, now)
        follower.step(now, DT)
        now += DT
    return now


class Camera:
    def __init__(
        self, person: float, per_torso: float, seed: int = 1, noise: float = 0.012
    ) -> None:
        self.person = person
        self.per_torso = per_torso
        self.noise = noise
        self.rng = random.Random(seed)
        self.history: deque[tuple[float, float]] = deque()
        self.next_frame = 0.0

    def truth(self, torso: float) -> float:
        return self.person - self.per_torso * torso

    def frame(self, now: float, torso: float) -> float | None:
        self.history.append((now, torso))
        while len(self.history) > 1 and self.history[1][0] <= now - 0.3:
            self.history.popleft()
        if now < self.next_frame:
            return None
        self.next_frame = now + 1 / 8
        x = self.truth(self.history[0][1]) + self.rng.gauss(0.0, self.noise)
        return x if abs(x) < 0.97 else None


def track(
    follower: Follower, camera: Camera, seconds: float, start: float = 0.0
) -> list[tuple[float, float, float]]:
    rows = []
    now = start
    jitter = random.Random(7)
    while now < start + seconds:
        x = camera.frame(now, follower.torso)
        if x is not None:
            follower.see(x, now)
        dt = DT * jitter.uniform(0.7, 1.4)
        now += dt
        out = follower.step(now, dt)
        rows.append((now, out["neck"], out["torso"]))
    return rows


def kinematics(rows: list[tuple[float, float, float]], joint: int) -> tuple[list, list]:
    vel = [
        (b[joint] - a[joint]) / (b[0] - a[0]) for a, b in itertools.pairwise(rows) if b[0] > a[0]
    ]
    times = [b[0] - a[0] for a, b in itertools.pairwise(rows)]
    acc = [(w - v) / t for v, w, t in zip(vel, vel[1:], times[1:], strict=False)]
    return vel, acc


def test_eyes_alone_cover_the_middle() -> None:
    f = Follower(0.8, 0.2)
    run(f, DEAD_ZONE - 0.05, 3.0)
    assert f.neck == 0.0 and f.torso == 0.0


def test_eyes_first_then_neck_then_torso_toward_person() -> None:
    f = Follower(0.8, 0.2)
    run(f, 0.9, NECK_DELAY_S - 0.05)
    assert f.neck == 0.0
    run(f, 0.9, TORSO_DELAY_S - NECK_DELAY_S, NECK_DELAY_S)
    assert f.neck > 0.3 and f.torso == 0.0
    run(f, 0.9, 2.5, TORSO_DELAY_S + 0.05)
    assert f.neck > 0.5 and f.torso > 0.2
    g = Follower(-0.8, -0.2)
    run(g, -0.9, 4.0)
    assert g.neck > 0.5 and g.torso > 0.2


def test_a_brief_glance_off_centre_does_not_move_the_head() -> None:
    f = Follower(0.8, 0.2)
    now = run(f, 0.9, NECK_DELAY_S - 0.05)
    run(f, 0.0, 2.0, now)
    assert f.neck == 0.0 and f.torso == 0.0


@pytest.mark.parametrize(("per_torso", "speed"), [(1.4, 0.2), (3.0, 0.5), (0.7, 0.3)])
def test_follow_eases_in_and_out_without_overshoot(per_torso: float, speed: float) -> None:
    f = Follower(0.8, speed)
    camera = Camera(0.9, per_torso)
    rows = track(f, camera, 20.0)
    assert f.torso_enabled
    assert abs(camera.truth(f.torso)) < CENTERED + 0.05
    assert min(camera.truth(torso) for _, _, torso in rows) > -0.1
    neck_v, neck_a = kinematics(rows, 1)
    torso_v, torso_a = kinematics(rows, 2)
    assert max(map(abs, neck_a)) <= NECK_ACCEL * BRAKE + 1e-6
    assert max(map(abs, torso_a)) <= TORSO_ACCEL * BRAKE + 1e-6
    assert max(map(abs, torso_v)) <= speed + 1e-6
    assert min(torso_v) > -1e-9
    signs = [v > 0 for v in neck_v if abs(v) > 1e-3]
    assert sum(a != b for a, b in itertools.pairwise(signs)) <= 1
    assert rows[-1][1] < max(neck for _, neck, _ in rows)


def test_noise_does_not_make_the_joints_dither() -> None:
    f = Follower(0.8, 0.0)
    camera = Camera(0.65, 0.0, noise=0.015)
    rows = track(f, camera, 12.0)
    ticks = {NECK.ticks(neck) for now, neck, _ in rows if now > 4.0}
    assert len(ticks) == 1
    assert NECK.ticks(rows[-1][1]) > NECK.center + 15


def test_runaway_guard_stops_a_torso_that_turns_away(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="ibot.body.follow")
    f = Follower(0.8, 0.2)
    camera = Camera(0.7, -1.4)
    rows = track(f, camera, 40.0)
    assert not f.torso_enabled
    assert any("flip the sign of [body] torso_speed" in r.getMessage() for r in caplog.records)
    assert max(torso for _, _, torso in rows) < 0.6
    assert abs(f.torso) < 0.01


def test_lost_person_freezes_holds_then_drifts_home() -> None:
    f = Follower(0.8, 0.2)
    last = run(f, 0.9, 2.5) - DT
    assert f.torso > 0.05
    rows = []
    now = last + DT
    while now < last + RETURN_S + 8.0:
        out = f.step(now, DT)
        rows.append((now, out["neck"], out["torso"]))
        now += DT
    at_loss = next(r for r in rows if r[0] >= last + FRESH_S)
    frozen = [r for r in rows if last + FRESH_S + 0.3 <= r[0] < last + RETURN_S]
    assert abs(frozen[0][2] - at_loss[2]) < 0.02
    assert all(r[1:] == frozen[0][1:] for r in frozen)
    assert rows[-1][1:] == (0.0, 0.0)
    homing = [r for r in rows if r[0] >= last + RETURN_S]
    _, torso_a = kinematics(homing, 2)
    assert max(map(abs, torso_a)) <= TORSO_ACCEL * BRAKE + 1e-6
    torso = [r[2] for r in homing]
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(torso))
    assert not f.tracking(now)


def test_head_x_is_in_camera_frame_units() -> None:
    assert Follower(0.8, 0.2).head_x(0.4) == pytest.approx(0.5)
    assert Follower(0.0, 0.2).head_x(0.4) == 0.0


class FakeDriver:
    def __init__(self, fail_channel: int | None = None, error: type[Exception] = OSError) -> None:
        self.writes: list[tuple[int, int]] = []
        self.fail_channel = fail_channel
        self.error = error
        self.lock = threading.Lock()

    def set_ticks(self, channel: int, ticks: int) -> None:
        if self.fail_channel in (channel, -1):
            raise self.error("bus error")
        with self.lock:
            self.writes.append((channel, ticks))

    def close(self) -> None:
        pass


def head_joints() -> dict[str, Joint]:
    return {"neck": NECK, "torso": TORSO}


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(body_module, "SOFT_START_S", 0.0)
    monkeypatch.setattr(body_module, "RETRY_S", (0.01, 0.02, 0.03))


def test_servo_body_turns_neck_toward_person_and_homes_on_close() -> None:
    async def go() -> None:
        bus = Bus()
        heads: list[float] = []
        bus.subscribe(HeadTurned, lambda m: heads.append(m.x), name="test-head")
        driver = FakeDriver()
        started = time.monotonic()
        body = ServoBody(bus, head_joints(), driver, Follower(0.8, 0.2))
        assert time.monotonic() - started < 0.1
        until = time.monotonic() + 2.0
        while time.monotonic() < until:
            bus.publish(PersonSeen(0.95, 0.0, 0.2))
            await asyncio.sleep(0.05)
        await bus.drain()
        neck = [t for ch, t in driver.writes if ch == 12]
        assert max(neck) > 300
        assert heads and max(heads) > 0.3
        body.close()
        last = {ch: t for ch, t in driver.writes}
        assert last == {12: 275, 13: 300}
        await bus.close()

    asyncio.run(go())


def test_failed_writes_do_not_move_the_reported_head(quick: None) -> None:
    async def go() -> None:
        bus = Bus()
        heads: list[float] = []
        bus.subscribe(HeadTurned, lambda m: heads.append(m.x), name="test-head")
        driver = FakeDriver()
        body = ServoBody(bus, head_joints(), driver, Follower(0.8, 0.2))
        await asyncio.sleep(0.1)
        driver.fail_channel = 12
        until = time.monotonic() + 1.0
        while time.monotonic() < until:
            bus.publish(PersonSeen(0.95, 0.0, 0.2))
            await asyncio.sleep(0.05)
        await bus.drain()
        assert all(h == 0.0 for h in heads)
        assert NECK.ticks(body._pose["neck"]) == NECK.center
        assert all(ch != 12 or t == 275 for ch, t in driver.writes)
        driver.fail_channel = None
        body.close()
        await bus.close()

    asyncio.run(go())


def test_write_errors_are_logged_at_most_every_ten_seconds(
    quick: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR, logger="ibot.body.body")
    monkeypatch.setitem(body_module.MODES, "idle", ((), (1e6, 1e6), (1e6, 1e6)))

    async def go() -> None:
        bus = Bus()
        driver = FakeDriver()
        body = ServoBody(bus, {"neck": NECK}, driver)
        await asyncio.sleep(0.05)
        driver.fail_channel = 12
        now = 0.0
        while now < 25.0:
            body._write({"neck": 0.5}, now)
            now += DT
        logged = [r for r in caplog.records if "servo write failed" in r.getMessage()]
        assert len(logged) == 3
        assert body._pose["neck"] == 0.0
        driver.fail_channel = None
        body.close()
        await bus.close()

    asyncio.run(go())


class Flaky(Follower):
    def __init__(self) -> None:
        super().__init__(0.8, 0.2)
        self.steps = 0

    def step(self, now: float, dt: float) -> dict[str, float]:
        self.steps += 1
        if self.steps == 10:
            raise RuntimeError("injected")
        return super().step(now, dt)


def test_body_thread_survives_an_injected_exception(
    quick: None, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR, logger="ibot.body.body")

    async def go() -> None:
        bus = Bus()
        heads: list[float] = []
        bus.subscribe(HeadTurned, lambda m: heads.append(m.x), name="test-head")
        driver = FakeDriver()
        reopened: list[FakeDriver] = []

        def reopen() -> FakeDriver:
            reopened.append(driver)
            return driver

        follower = Flaky()
        body = ServoBody(bus, head_joints(), driver, follower, reopen)
        until = time.monotonic() + 1.5
        while time.monotonic() < until:
            bus.publish(PersonSeen(0.95, 0.0, 0.2))
            await asyncio.sleep(0.05)
        await bus.drain()
        assert any("body motion failed" in r.getMessage() for r in caplog.records)
        assert len(reopened) == 1
        assert 0.0 in heads
        assert follower.steps > 20
        assert body._thread.is_alive()
        assert max(t for ch, t in driver.writes if ch == 12) > 300
        body.close()
        await bus.close()

    asyncio.run(go())


def test_body_gives_up_after_repeated_failures_and_the_app_keeps_running(
    quick: None, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR, logger="ibot.body.body")

    async def go() -> None:
        bus = Bus()
        bus.subscribe(HeadTurned, lambda m: None, name="test-head")
        driver = FakeDriver(fail_channel=-1, error=RuntimeError)
        opened: list[int] = []

        def reopen() -> FakeDriver:
            opened.append(1)
            return driver

        body = ServoBody(bus, head_joints(), driver, Follower(0.8, 0.2), reopen)
        for _ in range(100):
            if not body._thread.is_alive():
                break
            await asyncio.sleep(0.02)
        assert not body._thread.is_alive()
        assert len(opened) == 3
        assert any("hold still" in r.getMessage() for r in caplog.records)
        await asyncio.sleep(0.01)
        body.close()
        await bus.close()

    asyncio.run(go())


def test_servo_body_moves_arms_gently_while_speaking(monkeypatch: pytest.MonkeyPatch) -> None:
    from ibot.body.motion import TALK
    from ibot.messages import SpeechStarted

    monkeypatch.setitem(body_module.MODES, "speaking", (TALK, (0.0, 0.05), (2.0, 4.5)))

    async def go() -> None:
        bus = Bus()
        joints = {
            "right_shoulder": Joint("right_shoulder", 6, 75, 150, 300),
            "right_elbow": Joint("right_elbow", 5, 325, 350, 375),
            "left_elbow": Joint("left_elbow", 11, 275, 300, 325),
        }
        driver = FakeDriver()
        body = ServoBody(bus, joints, driver)
        await asyncio.sleep(0.8)
        start = len(driver.writes)
        bus.publish(SpeechStarted("u1"))
        await bus.drain()
        await asyncio.sleep(1.2)
        moved = driver.writes[start:]
        assert moved
        by_channel: dict[int, list[int]] = {}
        for ch, t in moved:
            by_channel.setdefault(ch, []).append(t)
        for ticks in by_channel.values():
            steps = [abs(b - a) for a, b in itertools.pairwise(ticks)]
            assert max(steps, default=0) <= 6
        body.close()
        await bus.close()

    asyncio.run(go())


class SleepyDriver(FakeDriver):
    def __init__(self) -> None:
        super().__init__()
        self.asleep = True

    def healthy(self) -> bool:
        return not self.asleep


def test_a_reset_servo_board_is_reinitialised(
    quick: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(body_module, "CHECK_S", 0.05)
    caplog.set_level(logging.ERROR, logger="ibot.body.body")

    async def go() -> None:
        bus = Bus()
        driver = SleepyDriver()
        fresh = FakeDriver()
        body = ServoBody(bus, head_joints(), driver, Follower(0.8, 0.2), lambda: fresh)
        for _ in range(100):
            if fresh.writes:
                break
            await asyncio.sleep(0.02)
        assert fresh.writes and body._thread.is_alive()
        assert any("servo board was reset" in (r.exc_text or "") for r in caplog.records)
        body.close()
        await bus.close()

    asyncio.run(go())
