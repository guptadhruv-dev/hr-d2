from __future__ import annotations

from pathlib import Path

from ibot.vision.watcher import claim, pick_target


def test_picks_largest_face_and_ignores_small_ones() -> None:
    faces = [(10, 50, 20, 20), (200, 60, 60, 60), (150, 100, 40, 40)]
    x, _, w = pick_target(faces, 320, 240, None, 35)
    assert w == 60
    assert round(x, 3) == round((200 + 30) / 320 * 2 - 1, 3)
    assert pick_target([(10, 10, 20, 20)], 320, 240, None, 35) is None


def test_stays_on_the_same_person_when_a_bigger_face_appears() -> None:
    first = pick_target([(20, 80, 50, 50)], 320, 240, None, 35)
    assert first is not None
    nxt = pick_target([(24, 82, 50, 50), (220, 80, 80, 80)], 320, 240, first, 35)
    assert nxt is not None and nxt[2] == 50
    gone = pick_target([(220, 80, 80, 80)], 320, 240, first, 35)
    assert gone is not None and gone[2] == 80


def test_guard_skips_camera_once_after_a_crash_but_never_after_power_loss(tmp_path: Path) -> None:
    guard = tmp_path / "vision-running"
    assert claim(guard, "boot-a")
    assert guard.read_text().startswith("boot-a\n")
    assert not claim(guard, "boot-a")
    assert claim(guard, "boot-a")
    assert claim(guard, "boot-b")
    assert claim(guard, "boot-c")


def test_target_is_plain_floats_even_from_numpy_boxes() -> None:
    import numpy as np

    boxes = [tuple(np.array([200, 60, 60, 60], dtype=np.float32))]
    target = pick_target(boxes, 320, 240, None, 35)
    assert target is not None
    assert all(type(v) is float for v in target)


def test_safe_mode_follows_the_boot_guard_file(tmp_path: Path, monkeypatch) -> None:
    from ibot.robot import safe_mode

    flag = tmp_path / "safe-mode"
    monkeypatch.delenv("HRD2_SAFE_MODE", raising=False)
    assert not safe_mode()
    monkeypatch.setenv("HRD2_SAFE_MODE", str(flag))
    assert not safe_mode()
    flag.write_text("2\n")
    assert safe_mode()
