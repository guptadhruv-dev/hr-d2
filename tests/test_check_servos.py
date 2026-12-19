from __future__ import annotations

import errno
import importlib.util
import itertools
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from ibot.body.motion import Joint

ROOT = Path(__file__).resolve().parents[1]
ADDRESS = 0x40
CALIBRATION = """
calibrated = true

[joints.neck]
channel = 12
min = 236
center = 275
max = 323

[joints.left_elbow]
channel = 11
min = 275
center = 300
max = 325
"""
ALL_OFF = [
    ("write", ADDRESS, 0xFA, 0),
    ("write", ADDRESS, 0xFB, 0),
    ("write", ADDRESS, 0xFC, 0),
    ("write", ADDRESS, 0xFD, 0x10),
]


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"tool_{name}", ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = load("check_servos")
pose = load("pose_servos")


class Chip:
    def __init__(self) -> None:
        self.regs = [0] * 256
        self.regs[0x00] = 0x11
        self.regs[0x01] = 0x04
        self.regs[0x02:0x06] = [0xE2, 0xE4, 0xE8, 0xE0]
        self.regs[0xFE] = 0x1E
        for ch in range(16):
            self.regs[0x09 + 4 * ch] = 0x10

    def set(self, reg: int, value: int) -> None:
        self.regs[reg] = value & 0x7F if reg == 0x00 else value
        if 0xFA <= reg <= 0xFD:
            for ch in range(16):
                self.regs[0x06 + 4 * ch + reg - 0xFA] = value

    def off(self, ch: int) -> int | None:
        high = self.regs[0x09 + 4 * ch]
        return None if high & 0x10 else self.regs[0x08 + 4 * ch] | (high & 0x0F) << 8


class FakeBus:
    def __init__(self, world: SimpleNamespace, n: int) -> None:
        if n not in world.buses:
            raise FileNotFoundError(errno.ENOENT, f"/dev/i2c-{n}")
        self.chips = world.buses[n]
        self.log = world.log

    def chip(self, address: int) -> Chip:
        if address not in self.chips:
            raise OSError(121, "Remote I/O error")
        return self.chips[address]

    def read_byte(self, address: int) -> int:
        self.log.append(("probe", address))
        if address == 0x70 and any(c.regs[0] & 0x01 for c in self.chips.values()):
            return 0
        self.chip(address)
        return 0

    def read_byte_data(self, address: int, reg: int) -> int:
        self.log.append(("read", address, reg))
        return self.chip(address).regs[reg]

    def write_byte_data(self, address: int, reg: int, value: int) -> None:
        self.log.append(("write", address, reg, value))
        self.chip(address).set(reg, value)

    def write_i2c_block_data(self, address: int, reg: int, data: list[int]) -> None:
        self.log.append(("block", address, reg, list(data)))
        chip = self.chip(address)
        step = 1 if chip.regs[0] & 0x20 else 0
        for i, value in enumerate(data):
            chip.set(reg + i * step, value)

    def read_i2c_block_data(self, address: int, reg: int, length: int) -> list[int]:
        chip = self.chip(address)
        step = 1 if chip.regs[0] & 0x20 else 0
        return [chip.regs[reg + i * step] for i in range(length)]

    def close(self) -> None:
        pass

    def __enter__(self) -> FakeBus:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    w = SimpleNamespace(buses={1: {ADDRESS: Chip()}}, log=[])
    monkeypatch.setitem(sys.modules, "smbus2", SimpleNamespace(SMBus=lambda n: FakeBus(w, n)))
    monkeypatch.setattr(check.time, "sleep", lambda s: None)
    monkeypatch.setattr(check.shutil, "which", lambda name: None)
    (tmp_path / "i2c-1").touch()
    monkeypatch.setattr(check, "DEV", str(tmp_path / "i2c-{}"))
    calibration = tmp_path / "robot.toml"
    calibration.write_text(CALIBRATION, encoding="utf-8")
    body = SimpleNamespace(i2c_bus=1, address=ADDRESS, frequency_hz=50.0, calibration=calibration)
    monkeypatch.setattr(check, "load_config", lambda: SimpleNamespace(body=body))
    monkeypatch.setattr(pose, "load_config", lambda: SimpleNamespace(body=body))
    return w


def writes(log: list[tuple]) -> list[tuple]:
    return [e for e in log if e[0] in ("write", "block")]


def test_scan_only_reads_and_reports_registers(world, capsys):
    chip = world.buses[1][ADDRESS]
    chip.regs[0x00] = 0x21
    chip.regs[0xFE] = 0x79
    chip.regs[0x06 + 4 * 12 : 0x0A + 4 * 12] = [0, 0, 0x2C, 0x01]
    assert check.main(["--scan"]) == 0
    out = capsys.readouterr().out
    assert writes(world.log) == []
    assert "bus 5" in out and "missing" in out
    assert "0x70 (all-call): answers" in out
    assert "PCA9685 power-up values" in out
    assert "MODE1     0x21  awake, auto-increment" in out
    assert "121 = 50.0 Hz" in out
    assert "12  neck" in out and "1.46 ms pulse" in out
    assert "FULL OFF" in out
    assert "servo power (V+)" in out


def test_scan_flags_a_chip_left_at_power_on(world, capsys):
    assert check.main(["--scan", "--bus", "1"]) == 0
    out = capsys.readouterr().out
    assert writes(world.log) == []
    assert "SLEEP is set" in out
    assert "power-on defaults" in out
    assert "no channel is sending a servo pulse" in out


def test_professor_init_writes_his_exact_sequence(world):
    board = check.ProfessorBoard(FakeBus(world, 1), ADDRESS, 50.0)
    assert world.log == [
        ("write", ADDRESS, 0x01, 0x04),
        ("write", ADDRESS, 0x00, 0x01),
        ("read", ADDRESS, 0x00),
        ("write", ADDRESS, 0x00, 0x01),
        ("read", ADDRESS, 0x00),
        ("write", ADDRESS, 0x00, 0x11),
        ("write", ADDRESS, 0xFE, 121),
        ("write", ADDRESS, 0x00, 0x01),
        ("write", ADDRESS, 0x00, 0x81),
    ]
    world.log.clear()
    board.set_ticks(12, 300)
    assert world.log == [
        ("write", ADDRESS, 0x36, 0),
        ("write", ADDRESS, 0x37, 0),
        ("write", ADDRESS, 0x38, 0x2C),
        ("write", ADDRESS, 0x39, 0x01),
    ]
    world.log.clear()
    board.close()
    assert world.log == ALL_OFF
    assert world.buses[1][ADDRESS].off(12) is None


class Recorder:
    def __init__(self, start: dict[int, int]) -> None:
        self.start = start
        self.writes: list[tuple[int, int]] = []

    def set_ticks(self, channel: int, off: int) -> None:
        self.writes.append((channel, off))

    def ticks(self, channel: int) -> int | None:
        return self.start.get(channel)


@pytest.mark.parametrize(
    ("channel", "start", "low", "high", "lowest", "highest"),
    [(11, 290, 275, 325, 275, 325), (3, 600, 150, 450, 240, 450), (5, None, 150, 450, 240, 360)],
)
def test_wiggle_stays_inside_limits_and_moves_smoothly(
    world, channel, start, low, high, lowest, highest
):
    board = Recorder({} if start is None else {channel: start})
    servos = check.Servos(board, {11: Joint("left_elbow", 11, 275, 300, 325)})
    servos.center(channel)
    servos.wiggle(channel, 60, 3)
    ticks = [t for ch, t in board.writes if ch == channel]
    assert all(low <= t <= high for t in ticks)
    assert (min(ticks), max(ticks), ticks[-1]) == (lowest, highest, 300)
    assert max(abs(b - a) for a, b in itertools.pairwise(ticks[1:])) <= 6


@pytest.mark.parametrize(("state", "code"), [("active", 2), ("activating", 2), ("inactive", 0)])
def test_refuses_while_the_app_runs(world, monkeypatch, capsys, state, code):
    calls = []
    monkeypatch.setattr(check.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(stdout=f"{state}\n"),
    )
    assert check.main(["--channels", "12", "--no-wait"]) == code
    assert calls == [["systemctl", "is-active", "hrd2"]]
    if code:
        assert world.log == []
        assert "sudo systemctl stop hrd2" in capsys.readouterr().err
    else:
        assert writes(world.log)


def test_channel_session_records_answers_and_releases(world, monkeypatch, capsys):
    answers = iter(["Neck", "nothing"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert check.main(["--channels", "12,3", "--init", "professor"]) == 0
    out = capsys.readouterr().out
    assert not [e for e in world.log if e[0] == "block"]
    assert ("write", ADDRESS, 0x15, 0x10) in world.log
    assert writes(world.log)[-4:] == ALL_OFF
    assert "matches config" in out and "no motion" in out
    assert "[joints.neck]\nchannel = 12\nmin = 236\ncenter = 275\nmax = 323" in out


def test_hold_leaves_the_joint_at_its_centre(world):
    assert check.main(["--joint", "neck", "--no-wait", "--hold"]) == 0
    assert writes(world.log)[-1][0] == "block"
    assert world.buses[1][ADDRESS].off(12) == 275


@pytest.mark.parametrize(
    ("text", "channels"),
    [("12,13,6", [12, 13, 6]), ("0-3,2,15", [0, 1, 2, 3, 15]), ("all", list(range(16)))],
)
def test_channel_list(text, channels):
    assert check.channel_list(text) == channels


@pytest.mark.parametrize("text", ["16", "3-1", "neck", "1-"])
def test_channel_list_rejects(text):
    with pytest.raises(check.argparse.ArgumentTypeError):
        check.channel_list(text)


@pytest.mark.parametrize("args", [["--set", "neck=330"], ["--channel", "12=230"]])
def test_pose_refuses_ticks_outside_a_joints_calibration(world, capsys, args):
    assert pose.main(args) == 2
    assert world.log == []
    assert "neck's calibrated range 236–323" in capsys.readouterr().err


def test_pose_keeps_the_wide_range_for_unknown_channels(world, capsys):
    assert pose.main(["--channel", "3=550", "--set", "neck=300"]) == 0
    chip = world.buses[1][ADDRESS]
    assert (chip.off(3), chip.off(12)) == (550, 300)
    assert pose.main(["--channel", "3=650"]) == 2
