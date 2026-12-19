from __future__ import annotations

import argparse
import errno
import math
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ibot.body.motion import CalibrationError, Joint, load_joints, min_jerk
from ibot.body.pca9685 import PCA9685
from ibot.config import load_config

MODE1 = 0x00
MODE2 = 0x01
SUBADR = (0x02, 0x03, 0x04, 0x05)
SUBADR_DEFAULTS = (0xE2, 0xE4, 0xE8, 0xE0)
LED0 = 0x06
ALL_LED = 0xFA
PRESCALE = 0xFE
RESTART = 0x80
EXTCLK = 0x40
AUTO_INCREMENT = 0x20
SLEEP = 0x10
ALLCALL = 0x01
INVRT = 0x10
OCH = 0x08
OUTDRV = 0x04
FULL = 0x10
FULL_OFF = 4096
POWER_ON = (0x11, 0x1E)
ALLCALL_ADDRESS = 0x70
SCAN_BUSES = (1, 5)
DEV = "/dev/i2c-{}"
UNKNOWN = (150, 300, 450)
RATE_HZ = 50.0
SPEED = 120.0
MIN_SEGMENT_S = 0.2
BUSY = {"active", "activating", "deactivating", "reloading", "refreshing"}
JOINT_NAMES = ("torso", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow")
NOTHING = {"nothing", "none", "no", "n"}
INITS = {
    "ours": "ibot driver: MODE2 0x04, MODE1 0x21 (auto-increment), all outputs off, wake, "
    "prescale, restart; 4-byte block writes per channel",
    "professor": "Gigi driver: MODE2 0x04, MODE1 0x01 (no auto-increment), wake, prescale, "
    "restart, outputs left as they were; single-byte writes per register",
}


class Board(Protocol):
    def set_ticks(self, channel: int, off: int) -> None: ...

    def ticks(self, channel: int) -> int | None: ...

    def release(self, channel: int) -> None: ...

    def release_all(self) -> None: ...

    def detach(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Channel:
    on: int
    off: int
    full_on: bool
    full_off: bool

    def pulse_ms(self, rate: float) -> float | None:
        if self.full_off or self.full_on:
            return None
        return (self.off - self.on) % 4096 / 4096 * 1000 / rate


@dataclass(frozen=True, slots=True)
class Limits:
    low: int
    center: int
    high: int
    joint: str | None


def open_bus(n: int) -> Any:
    from smbus2 import SMBus

    return SMBus(n)


def read_channel(bus: Any, address: int, channel: int) -> Channel:
    on_l, on_h, off_l, off_h = (
        bus.read_byte_data(address, LED0 + 4 * channel + i) for i in range(4)
    )
    return Channel(
        on_l | (on_h & 0x0F) << 8,
        off_l | (off_h & 0x0F) << 8,
        bool(on_h & FULL),
        bool(off_h & FULL),
    )


def hz(prescale: int) -> float:
    return 25_000_000.0 / (4096.0 * (prescale + 1))


class ProfessorBoard:
    def __init__(self, bus: Any, address: int, frequency_hz: float) -> None:
        self._bus = bus
        self._address = address
        w = bus.write_byte_data
        r = bus.read_byte_data
        w(address, MODE2, OUTDRV)
        w(address, MODE1, ALLCALL)
        time.sleep(0.005)
        w(address, MODE1, r(address, MODE1) & ~SLEEP)
        time.sleep(0.005)
        prescale = math.floor(25_000_000.0 / (4096.0 * frequency_hz) - 1.0 + 0.5)
        old = r(address, MODE1)
        w(address, MODE1, (old & 0x7F) | SLEEP)
        w(address, PRESCALE, prescale)
        w(address, MODE1, old)
        time.sleep(0.005)
        w(address, MODE1, old | RESTART)

    def set_ticks(self, channel: int, off: int) -> None:
        self._pwm(LED0 + 4 * channel, 0, off)

    def ticks(self, channel: int) -> int | None:
        c = read_channel(self._bus, self._address, channel)
        return None if c.full_off or c.full_on else c.off

    def release(self, channel: int) -> None:
        self._pwm(LED0 + 4 * channel, 0, FULL_OFF)

    def release_all(self) -> None:
        self._pwm(ALL_LED, 0, FULL_OFF)

    def detach(self) -> None:
        self._bus.close()

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self._bus.close()

    def _pwm(self, register: int, on: int, off: int) -> None:
        w = self._bus.write_byte_data
        a = self._address
        w(a, register, on & 0xFF)
        w(a, register + 1, (on >> 8) & 0xFF)
        w(a, register + 2, off & 0xFF)
        w(a, register + 3, (off >> 8) & 0xFF)


def open_board(init: str, n: int, address: int, frequency_hz: float) -> Board:
    if init == "ours":
        return PCA9685(n, address, frequency_hz)
    bus = open_bus(n)
    try:
        return ProfessorBoard(bus, address, frequency_hz)
    except OSError:
        bus.close()
        raise


def path(start: int, end: int) -> list[int]:
    steps = max(round(MIN_SEGMENT_S * RATE_HZ), round(abs(end - start) / SPEED * RATE_HZ))
    return [round(start + (end - start) * min_jerk(i / steps)) for i in range(1, steps + 1)]


class Servos:
    def __init__(self, board: Board, by_channel: dict[int, Joint]) -> None:
        self.board = board
        self.by_channel = by_channel

    def limits(self, channel: int) -> Limits:
        j = self.by_channel.get(channel)
        if j is None:
            return Limits(*UNKNOWN, None)
        return Limits(j.min, j.center, j.max, j.name)

    def write(self, channel: int, ticks: int) -> None:
        lim = self.limits(channel)
        self.board.set_ticks(channel, max(lim.low, min(lim.high, ticks)))

    def move(self, channel: int, start: int, end: int) -> None:
        for ticks in path(start, end):
            self.write(channel, ticks)
            time.sleep(1 / RATE_HZ)

    def current(self, channel: int) -> int | None:
        try:
            return self.board.ticks(channel)
        except OSError:
            return None

    def center(self, channel: int) -> int | None:
        lim = self.limits(channel)
        start = self.current(channel)
        if start is None:
            self.write(channel, lim.center)
            time.sleep(0.5)
        else:
            self.move(channel, max(lim.low, min(lim.high, start)), lim.center)
        return start

    def span(self, channel: int, amplitude: int) -> tuple[int, int]:
        lim = self.limits(channel)
        return max(lim.low, lim.center - amplitude), min(lim.high, lim.center + amplitude)

    def wiggle(self, channel: int, amplitude: int, times: int) -> None:
        low, high = self.span(channel, amplitude)
        pos = self.limits(channel).center
        for _ in range(times):
            for target in (high, low):
                self.move(channel, pos, target)
                pos = target
        self.move(channel, pos, self.limits(channel).center)


def read_joints(calibration: Path) -> tuple[dict[str, Joint], list[str]]:
    try:
        return load_joints(calibration), []
    except CalibrationError as e:
        problem = str(e)
    try:
        data = tomllib.loads(calibration.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}, [f"{problem}; every channel is kept to {UNKNOWN[0]}–{UNKNOWN[2]}"]
    joints: dict[str, Joint] = {}
    notes = [f"{problem}; using its joint limits anyway"]
    tables = data.get("joints")
    for name, j in (tables if isinstance(tables, dict) else {}).items():
        try:
            joints[name] = Joint(
                name, int(j["channel"]), int(j["min"]), int(j["center"]), int(j["max"])
            )
        except (KeyError, TypeError, ValueError) as e:
            notes.append(f"joints.{name} skipped ({e}); its channel counts as unknown")
    return joints, notes


def channel_list(text: str) -> list[int]:
    if text.strip().lower() == "all":
        return list(range(16))
    out: list[int] = []
    for part in text.split(","):
        first, sep, last = part.strip().partition("-")
        try:
            lo = int(first)
            hi = int(last) if sep else lo
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"expected channels like 12,13,6 or 0-15 or all, got {text!r}"
            ) from None
        if not 0 <= lo <= hi <= 15:
            raise argparse.ArgumentTypeError(f"channels are 0–15, got {part.strip()!r}")
        out.extend(range(lo, hi + 1))
    return list(dict.fromkeys(out))


def number(text: str) -> int:
    try:
        return int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a number like 64 or 0x40, got {text!r}"
        ) from None


def app_state() -> str | None:
    if shutil.which("systemctl") is None:
        return None
    done = subprocess.run(
        ["systemctl", "is-active", "hrd2"], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


def answers(bus: Any, address: int) -> str | None:
    try:
        bus.read_byte(address)
    except OSError as e:
        return "busy" if e.errno == errno.EBUSY else None
    return "ack"


def describe_mode1(v: int) -> str:
    words = ["ASLEEP (oscillator off)" if v & SLEEP else "awake"]
    words.append("auto-increment" if v & AUTO_INCREMENT else "no auto-increment")
    if v & ALLCALL:
        words.append("all-call on")
    if v & EXTCLK:
        words.append("EXTERNAL CLOCK")
    if v & RESTART:
        words.append("restart pending")
    return ", ".join(words)


def describe_mode2(v: int) -> str:
    words = ["totem-pole" if v & OUTDRV else "OPEN-DRAIN"]
    words.append("INVERTED" if v & INVRT else "not inverted")
    words.append("update on ACK" if v & OCH else "update on STOP")
    return ", ".join(words)


def problems(mode1: int, mode2: int, prescale: int, channels: list[Channel]) -> list[str]:
    out = []
    if mode1 & SLEEP:
        out.append("SLEEP is set: the oscillator is stopped, so no channel sends pulses")
    if mode1 & EXTCLK:
        out.append("EXTCLK is set: the chip waits for a clock on its EXTCLK pin")
    if (mode1, prescale) == POWER_ON:
        out.append("power-on defaults: nothing has set the chip up since it was powered")
    if not 40 <= hz(prescale) <= 60:
        out.append(f"{hz(prescale):.0f} Hz: hobby servos expect about 50 Hz")
    if not mode2 & OUTDRV:
        out.append("open-drain outputs: the signal lines need pull-ups to go high")
    if mode2 & INVRT:
        out.append("inverted outputs: servos get the complement of each pulse")
    if channels and all(c.full_off or c.full_on for c in channels):
        out.append("no channel is sending a servo pulse right now")
    return out


def scan(n: int, address: int, by_channel: dict[int, Joint]) -> bool:
    dev = Path(DEV.format(n))
    print(f"\n== bus {n}: {dev} ==")
    if not dev.exists():
        print("  missing: this bus is not enabled on this board")
        return False
    try:
        bus = open_bus(n)
    except PermissionError:
        print("  no permission: run with sudo, or add this user to the i2c group")
        return False
    except OSError as e:
        print(f"  can't open it: {e}")
        return False
    try:
        return report(bus, address, by_channel)
    except OSError as e:
        print(f"  read failed: {e}")
        return False
    finally:
        bus.close()


def report(bus: Any, address: int, by_channel: dict[int, Joint]) -> bool:
    seen = {a: answers(bus, a) for a in range(0x08, 0x78)}
    acks = " ".join(f"0x{a:02X}" for a, s in seen.items() if s == "ack")
    busy = " ".join(f"0x{a:02X}" for a, s in seen.items() if s == "busy")
    print(f"  answering: {acks or 'nothing'}")
    if busy:
        print(f"  claimed by a kernel driver (UU): {busy}")
    allcall = "answers" if seen[ALLCALL_ADDRESS] == "ack" else "no answer"
    print(f"  0x{ALLCALL_ADDRESS:02X} (all-call): {allcall}")
    status = seen[address] if address in seen else answers(bus, address)
    if status != "ack":
        why = "claimed by a kernel driver" if status == "busy" else "no answer"
        print(f"  0x{address:02X}: {why}; no servo board to read here")
        return False
    mode1, mode2, prescale = (bus.read_byte_data(address, r) for r in (MODE1, MODE2, PRESCALE))
    sub = tuple(bus.read_byte_data(address, r) for r in SUBADR)
    rate = hz(prescale)
    kind = "PCA9685 power-up values" if sub == SUBADR_DEFAULTS else "not PCA9685 defaults"
    print(f"  0x{address:02X}: answers")
    print(f"  SUBADR1-3, ALLCALLADR  {' '.join(f'{v:02X}' for v in sub)}  ({kind})")
    print(f"  MODE1     0x{mode1:02X}  {describe_mode1(mode1)}")
    print(f"  MODE2     0x{mode2:02X}  {describe_mode2(mode2)}")
    print(f"  PRESCALE  0x{prescale:02X}  {prescale} = {rate:.1f} Hz")
    channels = [read_channel(bus, address, ch) for ch in range(16)]
    print("  ch  joint            ON   OFF  output")
    for ch, c in enumerate(channels):
        joint = by_channel[ch].name if ch in by_channel else "-"
        ms = c.pulse_ms(rate)
        if c.full_off:
            out = "FULL OFF (no pulse)"
        elif c.full_on:
            out = "FULL ON (constant high)"
        else:
            out = f"{ms:.2f} ms pulse"
            if ms is not None and not 0.5 <= ms <= 2.5:
                out += "  ! outside 0.5–2.5 ms"
        print(f"  {ch:>2}  {joint:<15} {c.on:>4}  {c.off:>4}  {out}")
    found = problems(mode1, mode2, prescale, channels)
    for p in found:
        print(f"  ! {p}")
    if not found:
        print(
            "  the chip is set up and sending pulses: a servo on a pulsing channel that "
            "neither moves nor holds stiff points at servo power (V+), the OE pin or the plug"
        )
    return True


def show_modes(n: int, address: int, init: str) -> None:
    try:
        bus = open_bus(n)
        try:
            mode1, mode2, prescale = (
                bus.read_byte_data(address, r) for r in (MODE1, MODE2, PRESCALE)
            )
        finally:
            bus.close()
    except OSError as e:
        print(f"couldn't read the mode registers back: {e}")
        return
    print(f"init {init}: {INITS[init]}")
    print(f"  MODE1 0x{mode1:02X} ({describe_mode1(mode1)})")
    print(f"  MODE2 0x{mode2:02X} ({describe_mode2(mode2)})")
    print(f"  PRESCALE {prescale} = {hz(prescale):.1f} Hz")
    for p in problems(mode1, mode2, prescale, []):
        print(f"  ! {p}")


def try_channel(
    servos: Servos, n: int, channel: int, rate: float, args: argparse.Namespace
) -> str | None:
    lim = servos.limits(channel)
    ms = lim.center / 4096 * 1000 / rate
    if lim.joint:
        who = f"{lim.joint} (calibrated {lim.low}–{lim.center}–{lim.high})"
    else:
        who = f"no joint in the calibration (kept to {lim.low}–{lim.high})"
    print(f"\n──── bus {n} · channel {channel} · {who} ────")
    while True:
        start = servos.center(channel)
        low, high = servos.span(channel, args.ticks)
        frm = "off" if start is None else str(start)
        print(f"  {frm} → centre {lim.center} ({ms:.2f} ms), wiggle {low}–{high} ×{args.times}")
        servos.wiggle(channel, args.ticks, args.times)
        if args.no_wait:
            return ""
        try:
            answer = input("  what moved? joint name, 'nothing', r = again, q = stop: ").strip()
        except EOFError:
            return ""
        if answer.lower() == "q":
            return None
        if answer.lower() != "r":
            return answer


def normal(answer: str) -> str:
    return answer.strip().lower().replace(" ", "_").replace("-", "_")


def summarize(
    results: list[tuple[int, str]],
    by_channel: dict[int, Joint],
    joints: dict[str, Joint],
    n: int,
    init: str,
) -> None:
    known = set(JOINT_NAMES) | set(joints)
    named: dict[str, list[int]] = {}
    print(f"\nsummary: bus {n}, init {init}")
    print("  ch  config          you saw")
    for ch, answer in results:
        config = by_channel[ch].name if ch in by_channel else "-"
        name = normal(answer)
        notes = []
        if name in known:
            named.setdefault(name, []).append(ch)
            if name == config:
                notes.append("matches config")
            else:
                if name in joints:
                    notes.append(f"config puts {name} on channel {joints[name].channel}")
                else:
                    notes.append(f"{name} is not in the calibration")
                if config != "-":
                    notes.append(f"config expects {config} here")
        elif name in NOTHING:
            notes.append("no motion")
        print(f"  {ch:>2}  {config:<15} {answer or '-':<16} {'; '.join(notes)}".rstrip())
    if not named:
        return
    print("\nsuggested channel map for config/robot.toml (limits from the current calibration):")
    for name, chans in named.items():
        if len(chans) > 1:
            print(f"! {name} was named on channels {', '.join(map(str, chans))}: check them again")
            continue
        print(f"\n[joints.{name}]\nchannel = {chans[0]}")
        j = joints.get(name)
        if j is None:
            print("# not calibrated: add min, center and max before using it")
        else:
            print(f"min = {j.min}\ncenter = {j.center}\nmax = {j.max}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Servo diagnostic. --scan reads the PCA9685 without writing. Otherwise each "
        "joint or channel glides to its centre and wiggles, and you say what moved. "
        "Stop the robot app first: sudo systemctl stop hrd2."
    )
    parser.add_argument("--scan", action="store_true", help="read-only report of buses 1 and 5")
    parser.add_argument("--bus", type=int, help="I²C bus (default: config)")
    parser.add_argument("--address", type=number, help="default: config (0x40)")
    parser.add_argument("--init", choices=tuple(INITS), default="ours")
    parser.add_argument("--joint", action="append", default=[], help="calibrated joint, repeatable")
    parser.add_argument("--channels", type=channel_list, help="12,13,6 or 0-15 or all")
    parser.add_argument("--ticks", type=int, default=20, help="wiggle ± this many ticks (1–100)")
    parser.add_argument("--times", type=int, default=3, help="wiggles per channel (1–10)")
    parser.add_argument("--no-wait", action="store_true", help="don't stop after each channel")
    parser.add_argument("--hold", action="store_true", help="leave outputs on at exit")
    parser.add_argument("--calibration", type=Path, help="default: config [body] calibration")
    args = parser.parse_args(argv)
    if not 1 <= args.ticks <= 100:
        parser.error("--ticks must be 1–100")
    if not 1 <= args.times <= 10:
        parser.error("--times must be 1–10")
    cfg = load_config().body
    n = cfg.i2c_bus if args.bus is None else args.bus
    address = cfg.address if args.address is None else args.address
    joints, notes = read_joints(args.calibration or cfg.calibration)
    by_channel: dict[int, Joint] = {}
    for j in joints.values():
        if by_channel.setdefault(j.channel, j) is not j:
            notes.append(f"{j.name} shares channel {j.channel}; using {by_channel[j.channel].name}")
    for note in notes:
        print(f"note: {note}")
    if args.scan:
        buses = [args.bus] if args.bus is not None else sorted({*SCAN_BUSES, cfg.i2c_bus})
        for b in buses:
            scan(b, address, by_channel)
        return 0
    state = app_state()
    if state in BUSY:
        print(
            f"hrd2 is {state} and drives the servos; stop it first: sudo systemctl stop hrd2",
            file=sys.stderr,
        )
        return 2
    missing = [name for name in args.joint if name not in joints]
    if missing:
        print(f"unknown joint {', '.join(missing)}; known: {', '.join(joints)}", file=sys.stderr)
        return 2
    chosen = [joints[name].channel for name in args.joint] + (args.channels or [])
    channels = list(dict.fromkeys(chosen or [j.channel for j in joints.values()]))
    if not channels:
        print("no calibrated joints; pass --channels", file=sys.stderr)
        return 2
    try:
        board = open_board(args.init, n, address, cfg.frequency_hz)
    except ImportError:
        print("smbus2 is missing: install the body extra (ibot[body])", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"can't set up the PCA9685 at 0x{address:02X} on bus {n}: {e}", file=sys.stderr)
        print("run --scan to see which bus and address answer", file=sys.stderr)
        return 1
    show_modes(n, address, args.init)
    known = ", ".join(f"{j.name}={j.channel}" for j in joints.values()) or "none"
    print(f"calibrated joints: {known}; other channels stay within {UNKNOWN[0]}–{UNKNOWN[2]}")
    servos = Servos(board, by_channel)
    results: list[tuple[int, str]] = []
    try:
        for ch in channels:
            answer = try_channel(servos, n, ch, cfg.frequency_hz, args)
            if answer is None:
                break
            results.append((ch, answer))
            if not args.hold and ch not in by_channel:
                board.release(ch)
    except KeyboardInterrupt:
        print("\ninterrupted")
    except OSError as e:
        print(f"\nI²C error: {e}. A brownout as the servos start, or a loose SDA/SCL wire")
    finally:
        try:
            if args.hold:
                board.detach()
                print("\noutputs left on (--hold)")
            else:
                board.close()
                print("\nreleased every output")
        except OSError as e:
            print(f"\ncouldn't release the outputs: {e}")
    summarize(results, by_channel, joints, n, args.init)
    return 0


if __name__ == "__main__":
    sys.exit(main())
