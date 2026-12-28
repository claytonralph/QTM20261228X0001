"""Replay a recording (Q1 binary, CSV, JSON lines, or a GENESIS .txt file). For laboratory mode and analysis only:
every event is flagged REPLAYED and can never feed live key generation."""
from ..events import DeviceInfo
from .base import Driver, Pulse


class Replay(Driver):
    def __init__(self, path):
        self.path = path

    def open(self):
        from ..storage import read_events
        meta, events = read_events(self.path)
        self.events = iter(events)
        self.info = DeviceInfo(meta.get("model", "REPLAY"), "replay of " + meta.get("firmware", "?"),
                               meta.get("serial", ""), self.path, int(meta.get("clock_frequency_hz", 2_000_000)),
                               measures_width=bool(meta.get("measures_width", False)), simulated=True)
        return self

    def read(self, timeout=0.5):
        e = next(self.events, None)
        if e is None:
            raise EOFError("End of recording.")
        return Pulse(e.timestamp_ticks, e.width_ticks, bool(e.quality_flags & 2))
