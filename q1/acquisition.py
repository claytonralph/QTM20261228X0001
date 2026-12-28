"""Q1 Acquisition Engine: turns any driver's pulses into Events, notices disconnections and reconnects by itself."""
import threading
import time

from .drivers.base import Corrupted, DeviceError, Disconnected, Heartbeat, Unsupported
from .events import Event, Flag


class Status:
    CONNECTING, RUNNING, DISCONNECTED, STOPPED, FAILED = "connecting", "running", "disconnected", "stopped", "failed"


class Acquisition:
    """Runs a driver, producing Events. Callbacks run on the acquisition thread:

        on_event(event), on_heartbeat(device_ticks, host_monotonic), on_status(status, message, device_info)

    make_driver() is called for every (re)connection, so a device that comes back on another port is found again.
    """
    def __init__(self, make_driver, on_event, on_status=None, on_heartbeat=None, reconnect=True,
                 retry_s=2.0, first_event_id=0):
        self.make_driver, self.on_event = make_driver, on_event
        self.on_status = on_status or (lambda *a: None)
        self.on_heartbeat = on_heartbeat or (lambda *a: None)
        self.reconnect, self.retry_s = reconnect, retry_s
        self.next_id, self.stop_flag, self.thread, self.info = first_event_id, threading.Event(), None, None
        self.connections = 0

    def start(self):
        self.thread = threading.Thread(target=self.run, name="q1-acquisition", daemon=True)
        self.thread.start()
        return self

    def stop(self, wait=5.0):
        self.stop_flag.set()
        if self.thread:
            self.thread.join(wait)

    def run(self):
        while not self.stop_flag.is_set():
            self.on_status(Status.CONNECTING, "Connecting", None)
            try:
                drv = self.make_driver()
                drv.open()
            except Unsupported as e:
                self.on_status(Status.FAILED, str(e), None); return
            except (DeviceError, OSError) as e:
                self.on_status(Status.DISCONNECTED, str(e), None)
                if not self.reconnect: return
                self.stop_flag.wait(self.retry_s); continue
            self.info = drv.info
            self.connections += 1
            self.on_status(Status.RUNNING, "Connected: %s, firmware %s" % (drv.info.source, drv.info.firmware), drv.info)
            try:
                self._pump(drv)
            except EOFError:
                self.on_status(Status.STOPPED, "End of recording", drv.info); drv.close(); return
            except (Disconnected, Corrupted, OSError) as e:
                self.on_status(Status.DISCONNECTED, str(e), drv.info)
            finally:
                drv.close()
            if not self.reconnect or self.stop_flag.is_set():
                break
            self.stop_flag.wait(self.retry_s)
        self.on_status(Status.STOPPED, "Stopped", self.info)

    def _pump(self, drv):
        info, prev, base_flags = drv.info, None, 0
        if info.simulated:
            base_flags |= Flag.SIMULATED
        if drv.__class__.__name__ in ("Replay", "AudioFile"):
            base_flags |= Flag.REPLAYED
        first_flags = Flag.FIRST_AFTER_CONNECT | (Flag.RECONNECTED if self.connections > 1 else 0)
        while not self.stop_flag.is_set():
            r = drv.read(0.5)
            if r is None:
                continue
            if isinstance(r, Heartbeat):
                self.on_heartbeat(r.ticks, time.monotonic())
                continue
            flags = base_flags
            if prev is None:
                flags |= first_flags
            if r.missing_before:
                flags |= Flag.MISSING_BEFORE
            if info.max_width_ticks and r.width >= info.max_width_ticks:
                flags |= Flag.WIDTH_LONG
            e = Event(self.next_id, r.ticks, -1 if prev is None else r.ticks - prev, info.clock_frequency_hz,
                      info.source, info.timestamp_origin, int(flags), r.width)
            self.next_id += 1
            prev = r.ticks
            self.on_event(e)
