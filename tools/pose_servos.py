from __future__ import annotations

import argparse
import sys
import time

from ibot.body.motion import CalibrationError, Joint, load_joints
from ibot.body.pca9685 import AUTO_INCREMENT, MODE1, PCA9685, SLEEP
from ibot.config import load_config

SAFE = (100, 600)
TICKS_PER_S = 150.0
RATE_HZ = 50.0


def glide(driver: PCA9685, channel: int, target: int) -> None:
    start = driver.ticks(channel)
    if start is None:
        driver.set_ticks(channel, target)
        return
    steps = max(1, round(abs(target - start) / TICKS_PER_S * RATE_HZ))
    for i in range(1, steps + 1):
        driver.set_ticks(channel, round(start + (target - start) * i / steps))
        time.sleep(1 / RATE_HZ)


def pair(text: str) -> tuple[str, int]:
    name, _, value = text.partition("=")
    if not name or not value.isdigit():
        raise argparse.ArgumentTypeError(f"expected NAME=TICKS, got {text!r}")
    return name, int(value)


def is_set_up(bus: int, address: int) -> bool:
    from smbus2 import SMBus

    with SMBus(bus) as b:
        mode1 = b.read_byte_data(address, MODE1)
    return mode1 & (AUTO_INCREMENT | SLEEP) == AUTO_INCREMENT


def plan(args: argparse.Namespace, joints: dict[str, Joint]) -> dict[int, tuple[str, int]]:
    by_channel = {j.channel: j for j in joints.values()}
    targets: dict[int, tuple[str, int]] = {}
    if not args.set and not args.channel:
        targets = {j.channel: (name, j.center) for name, j in joints.items()}
    for name, ticks in args.set:
        if name not in joints:
            raise ValueError(f"unknown joint {name!r}; known: {', '.join(joints)}")
        targets[joints[name].channel] = (name, ticks)
    for channel, ticks in args.channel:
        if not channel.isdigit() or not 0 <= int(channel) <= 15:
            raise ValueError(f"channel must be 0–15, got {channel!r}")
        joint = by_channel.get(int(channel))
        label = f"channel {channel} ({joint.name})" if joint else f"channel {channel}"
        targets[int(channel)] = (label, ticks)
    for channel, (name, ticks) in targets.items():
        joint = by_channel.get(channel)
        low, high = (joint.min, joint.max) if joint else SAFE
        if not low <= ticks <= high:
            where = f"{joint.name}'s calibrated range" if joint else "the uncalibrated range"
            raise ValueError(f"{name}: {ticks} is outside {where} {low}–{high}")
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hold the servos still: every joint at its center, or at the given ticks. "
        "Known joints stay within their calibrated min–max, other channels within 100–600. "
        "The outputs stay on after exit; stop the robot app first."
    )
    parser.add_argument("--set", type=pair, action="append", default=[], metavar="JOINT=TICKS")
    parser.add_argument("--channel", type=pair, action="append", default=[], metavar="CH=TICKS")
    parser.add_argument("--release", action="store_true", help="turn every output off (limp)")
    args = parser.parse_args(argv)
    cfg = load_config().body
    targets: dict[int, tuple[str, int]] = {}
    if not args.release:
        try:
            targets = plan(args, load_joints(cfg.calibration))
        except CalibrationError as e:
            print(f"{e}; tools/check_servos.py works without it", file=sys.stderr)
            return 2
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
    ready = is_set_up(cfg.i2c_bus, cfg.address)
    if not ready:
        print("the chip was not set up for this driver: setting it up (outputs turn off first)")
    driver = PCA9685(cfg.i2c_bus, cfg.address, cfg.frequency_hz, reset=not ready)
    try:
        if args.release:
            driver.release_all()
            print("released every output")
            return 0
        for channel, (name, ticks) in targets.items():
            glide(driver, channel, ticks)
            print(f"{name}: channel {channel} at {ticks}")
    finally:
        driver.detach()
    return 0


if __name__ == "__main__":
    sys.exit(main())
