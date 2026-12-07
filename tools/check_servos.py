from __future__ import annotations

import argparse
import sys
import time

from ibot.body.motion import load_joints, trajectory
from ibot.body.pca9685 import PCA9685
from ibot.config import load_config


def move(driver: PCA9685, joint, frm: float, to: float) -> float:
    for pose in trajectory([(1.0, {joint.name: to})], {joint.name: frm}, 30.0, max_speed=1.0):
        driver.set_ticks(joint.channel, joint.ticks(pose[joint.name]))
        time.sleep(1 / 30)
    return to


def main() -> int:
    parser = argparse.ArgumentParser(description="Move each joint gently: center, then ± amplitude")
    parser.add_argument("--joint", action="append", help="only these joints")
    parser.add_argument("--amplitude", type=float, default=0.3)
    parser.add_argument("--yes", action="store_true", help="don't ask before each joint")
    args = parser.parse_args()
    cfg = load_config().body
    joints = load_joints(cfg.calibration)
    driver = PCA9685(cfg.i2c_bus, cfg.address, cfg.frequency_hz)
    try:
        for name, joint in joints.items():
            if args.joint and name not in args.joint:
                continue
            print(f"{name}: channel {joint.channel}, ticks {joint.min}–{joint.center}–{joint.max}")
            if not args.yes and input("  move it? [y/N] ").strip().lower() != "y":
                continue
            driver.set_ticks(joint.channel, joint.center)
            time.sleep(0.5)
            v = move(driver, joint, 0.0, -args.amplitude)
            v = move(driver, joint, v, args.amplitude)
            move(driver, joint, v, 0.0)
            print("  done; it should have moved one way, the other, and back to center")
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
