"""Device discovery. Add a new detector by writing a Driver subclass and listing its USB identity here."""
from .base import Corrupted, DeviceError, Disconnected, Driver, Heartbeat, Pulse, Unsupported
from .genesis import GenesisArduino
from .replay import Replay
from .simulated import Simulated
from .soeks import Soeks
from .audio import AudioFile, AudioInput, ClickDetector
from . import genesis, soeks


def discover():
    """Connected detectors as a list of (driver class, port, USB serial number, description)."""
    from serial.tools import list_ports
    found = []
    for p in list_ports.comports():
        ids = (p.vid, p.pid)
        for cls, table in ((GenesisArduino, genesis.USB_IDS), (Soeks, soeks.USB_IDS)):
            if any(v == p.vid and (pid is None or pid == p.pid) for v, pid in table):
                found.append((cls, p.device, p.serial_number or "", p.description or p.device))
    return found


def find(serial_number=None):
    """A driver for the one connected detector (or the one with this USB serial number)."""
    from ..gates import USB_REASON
    raise Unsupported(USB_REASON)
