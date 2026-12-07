from __future__ import annotations

import math
import time

MODE1 = 0x00
MODE2 = 0x01
PRESCALE = 0xFE
LED0_ON_L = 0x06
ALL_LED_ON_L = 0xFA
SLEEP = 0x10
AUTO_INCREMENT = 0x20
ALLCALL = 0x01
OUTDRV = 0x04
RESTART = 0x80
FULL_OFF = 4096


class PCA9685:
    def __init__(self, bus: int, address: int, frequency_hz: float) -> None:
        from smbus2 import SMBus

        self._address = address
        self._bus = SMBus(bus)
        try:
            self._setup(frequency_hz)
        except OSError:
            self._bus.close()
            raise

    def _setup(self, frequency_hz: float) -> None:
        w = self._bus.write_byte_data
        a = self._address
        w(a, MODE2, OUTDRV)
        w(a, MODE1, ALLCALL | AUTO_INCREMENT)
        time.sleep(0.005)
        self.release_all()
        mode1 = self._bus.read_byte_data(a, MODE1) & ~SLEEP
        w(a, MODE1, mode1)
        time.sleep(0.005)
        prescale = math.floor(25_000_000.0 / (4096.0 * frequency_hz) - 1.0 + 0.5)
        old = self._bus.read_byte_data(a, MODE1)
        w(a, MODE1, (old & 0x7F) | SLEEP)
        w(a, PRESCALE, prescale)
        w(a, MODE1, old)
        time.sleep(0.005)
        w(a, MODE1, old | RESTART)

    def set_ticks(self, channel: int, off: int) -> None:
        self._write(LED0_ON_L + 4 * channel, 0, off)

    def release(self, channel: int) -> None:
        self._write(LED0_ON_L + 4 * channel, 0, FULL_OFF)

    def release_all(self) -> None:
        self._write(ALL_LED_ON_L, 0, FULL_OFF)

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self._bus.close()

    def _write(self, register: int, on: int, off: int) -> None:
        data = [on & 0xFF, (on >> 8) & 0x1F, off & 0xFF, (off >> 8) & 0x1F]
        self._bus.write_i2c_block_data(self._address, register, data)
