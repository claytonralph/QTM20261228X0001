"""Driver interface. A driver turns one kind of detector into a stream of raw pulses. Q1 never writes to a device:
drivers only open, read and close (an Arduino is restarted by the DTR line when the port opens, as usual)."""
from dataclasses import dataclass


class DeviceError(Exception):
    """Generic device problem."""


class Disconnected(DeviceError):
    """The device went away or stopped responding."""


class Corrupted(DeviceError):
    """Data from the device failed validation."""


class Unsupported(DeviceError):
    """The device is recognised, but Q1 can't read pulses from it (yet)."""


@dataclass
class Pulse:
    ticks: int              # device time stamp, already unwrapped to 64 bits by the driver
    width: int = -1         # in device ticks, -1 if not measured
    missing_before: bool = False


@dataclass
class Heartbeat:
    ticks: int              # device clock at that moment, unwrapped


class Driver:
    """Subclasses set `info` in open() and return Pulse, Heartbeat or None (nothing within timeout) from read()."""
    info = None

    def open(self):
        raise NotImplementedError

    def read(self, timeout=0.5):
        raise NotImplementedError

    def close(self):
        pass

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *a):
        self.close()


class Unwrapper:
    """Turns a wrapping device counter into a 64-bit time. A step backwards that isn't a wrap is corruption."""
    def __init__(self, bits):
        self.mod, self.prev, self.base = 1 << bits, None, 0

    def __call__(self, v):
        if self.prev is not None:
            if (v - self.prev) % self.mod >= self.mod // 2:
                raise Corrupted("Time stamp went backwards (rollback or garbled data).")
            if v < self.prev:
                self.base += self.mod
        self.prev = v
        return self.base + v
