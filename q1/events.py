"""The Q1 event: one detected pulse, in a device-independent form."""
import enum
import json
from dataclasses import asdict, dataclass


class Flag(enum.IntFlag):
    """quality_flags bits. Zero means nothing unusual."""
    NONE = 0
    FIRST_AFTER_CONNECT = 1      # first event of a connection: no interval
    MISSING_BEFORE = 2           # the device reported lost events just before this one
    WIDTH_UNUSUAL = 4            # pulse width outside the characterised range
    WIDTH_LONG = 8               # signal stuck active (width at the device's maximum)
    RECONNECTED = 16             # first event after an automatic reconnection
    SIMULATED = 32               # not from a physical detector
    REPLAYED = 64                # read back from a recording, not live
    HOST_TIMESTAMP = 128         # time stamp taken by the computer, not the device


@dataclass
class Event:
    event_id: int
    timestamp_ticks: int
    interval_ticks: int          # -1 when unknown (first event after connecting)
    clock_frequency_hz: int
    source: str
    timestamp_origin: str = "device"
    quality_flags: int = 0
    width_ticks: int = -1        # -1 when the device doesn't measure widths

    def to_json(self):
        return json.dumps(asdict(self), separators=(",", ":"))

    @property
    def seconds(self):
        return self.timestamp_ticks / self.clock_frequency_hz


@dataclass
class DeviceInfo:
    """What a driver reports about its device. Firmware identification is mandatory."""
    model: str
    firmware: str
    serial: str
    port: str
    clock_frequency_hz: int
    timestamp_origin: str = "device"
    measures_width: bool = False
    reports_missing: bool = False
    heartbeat: bool = False
    simulated: bool = False
    max_width_ticks: int = 0

    @property
    def source(self):
        return self.model + ("" if not self.serial else ":" + self.serial)
