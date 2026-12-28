"""GENESIS Arduino Uno R3 with firmware version 2 (genesis_qrng.ino): 2 MHz time stamps, pulse widths,
lost-event reports and a heartbeat each second. Load the firmware once with `genesis setup` (genesis-qrng)."""
import time

from ..events import DeviceInfo
from .base import Corrupted, Disconnected, Driver, Heartbeat, Pulse, Unwrapper, Unsupported
from ..gates import USB_REASON

BANNER = "# GENESIS-QRNG 2 tick=0.5us gap=2000 width=1"
USB_IDS = {(0x2341, None), (0x2A03, None), (0x1A86, 0x7523), (0x0403, 0x6001), (0x10C4, 0xEA60)}
SILENCE = 5.0


def open_serial(port, baud, timeout):
    """Replaced in tests by a simulated chip."""
    import serial
    try:
        return serial.Serial(port, baud, timeout=timeout)
    except serial.SerialException as e:
        raise Disconnected(f"Can't open {port}: {e}") from e


class GenesisArduino(Driver):
    def __init__(self, port, serial_number=""):
        self.port, self.serial_number, self.s = port, serial_number, None

    def open(self, wait=5.0):
        raise Unsupported(USB_REASON)

    def read(self, timeout=0.5):
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return None
            self.s.timeout = min(left, 0.5)
            try:
                raw = self.s.readline()
            except Exception as e:
                raise Disconnected("USB connection lost.") from e
            now = time.monotonic()
            if not raw:
                if now - self.alive > SILENCE:
                    raise Disconnected("The device stopped responding.")
                continue
            self.alive = now
            line = raw.decode("ascii", "replace").strip()
            if line.startswith("# H "):
                return Heartbeat(self.beats(self._hex(line[4:], 8)))
            if line.startswith("# LOST"):
                self.lost = True
                continue
            if line.startswith("#"):
                raise Disconnected("The device restarted.")
            p = line.split()
            if len(p) != 2:
                raise Corrupted("Malformed line from device.")
            t, w = self._hex(p[0], 8), self._hex(p[1], 4)
            pulse = Pulse(self.clicks(t), w, self.lost)
            self.lost = False
            return pulse

    @staticmethod
    def _hex(s, digits):
        if not 0 < len(s) <= digits or any(c not in "0123456789ABCDEF" for c in s):
            raise Corrupted("Malformed number from device.")
        return int(s, 16)

    def close(self):
        if self.s:
            try:
                self.s.close()
            finally:
                self.s = None
