from __future__ import annotations

from pathlib import Path

import pytest

from ibot.body.motion import GESTURES, CalibrationError, Joint, load_joints, min_jerk, trajectory

ROOT = Path(__file__).resolve().parents[1]


def test_ticks_map_piecewise_and_clamp() -> None:
    j = Joint("neck", 1, 200, 275, 350)
    assert j.ticks(0.0) == 275
    assert j.ticks(-0.5) == 238
    assert j.ticks(0.5) == 312
    assert 200 <= j.ticks(-5) <= j.ticks(5) <= 350


def test_min_jerk_endpoints_and_symmetry() -> None:
    assert min_jerk(0) == 0 and min_jerk(1) == 1
    assert min_jerk(0.5) == pytest.approx(0.5)
    assert min_jerk(-1) == 0 and min_jerk(2) == 1


def test_trajectory_reaches_targets_within_speed_limit() -> None:
    start = {"neck": 0.0, "right_shoulder": 0.0, "right_elbow": 0.0}
    poses = list(trajectory(GESTURES["wave"], start, 30.0, max_speed=2.5))
    assert len(poses) == round(2.4 * 30)
    prev = start
    for pose in poses:
        for name in start:
            assert abs(pose[name] - prev[name]) <= 2.5 / 30 + 1e-9
        prev = pose
    assert poses[-1]["right_shoulder"] == pytest.approx(0.0, abs=1e-6)
    assert max(p["right_shoulder"] for p in poses) > 0.7
    assert all(p["neck"] == 0.0 for p in poses)


def test_speed_limited_move_still_reaches_target() -> None:
    poses = list(trajectory([(0.1, {"neck": 0.9})], {"neck": -0.9}, 30.0, max_speed=1.0))
    assert poses[-1]["neck"] == pytest.approx(0.9)
    assert len(poses) > 3


def test_trajectory_ignores_unknown_joints() -> None:
    poses = list(trajectory([(0.5, {"tail": 1.0, "neck": 0.5})], {"neck": 0.0}))
    assert set(poses[-1]) == {"neck"}
    assert poses[-1]["neck"] == pytest.approx(0.5)


def test_example_calibration_is_refused_until_marked(tmp_path: Path) -> None:
    example = ROOT / "config" / "robot.example.toml"
    with pytest.raises(CalibrationError, match="calibrated = true"):
        load_joints(example)
    marked = tmp_path / "robot.toml"
    marked.write_text(example.read_text().replace("calibrated = false", "calibrated = true"))
    joints = load_joints(marked)
    assert set(joints) == {
        "torso",
        "neck",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
    }


def test_duplicate_channels_rejected(tmp_path: Path) -> None:
    path = tmp_path / "robot.toml"
    path.write_text(
        "calibrated = true\n[joints.a]\nchannel = 1\nmin = 1\ncenter = 2\nmax = 3\n"
        "[joints.b]\nchannel = 1\nmin = 1\ncenter = 2\nmax = 3\n"
    )
    with pytest.raises(CalibrationError, match="share a channel"):
        load_joints(path)
