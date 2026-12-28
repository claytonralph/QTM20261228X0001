"""Test helpers. 'LiveSim' is a simulated detector that reports itself as physical: TEST ONLY, so the live modes and
the Guardian's live checks can be exercised without hardware."""
import dataclasses
import time

import q1
from q1.drivers.base import Pulse


class LiveSim(q1.Simulated):
    def open(self):
        super().open()
        self.info = dataclasses.replace(self.info, model="LIVE-TEST", firmware="test 1", serial="T1", simulated=False)
        return self


def collect(driver, n):
    """n Events from a driver, through the real acquisition code path, without threads."""
    out = []
    acq = q1.Acquisition(lambda: driver, out.append, reconnect=False)
    driver.open()
    acq.info = driver.info
    acq.connections = 1
    try:
        while len(out) < n:
            r = driver.read()
            if isinstance(r, Pulse):
                flags = (q1.Flag.SIMULATED if driver.info.simulated else 0) | (q1.Flag.FIRST_AFTER_CONNECT if not out else 0) \
                    | (q1.Flag.MISSING_BEFORE if r.missing_before else 0)
                prev = out[-1].timestamp_ticks if out else None
                out.append(q1.Event(len(out), r.ticks, -1 if prev is None else r.ticks - prev, driver.info.clock_frequency_hz,
                                    driver.info.source, driver.info.timestamp_origin, int(flags), r.width))
    except (q1.DeviceError, EOFError):
        pass
    return out


_model = {}


def live_model(permutations=200):
    """A qualified model of the LiveSim source (built once per test session)."""
    if "m" not in _model:
        ev = collect(LiveSim(seed=101), 3000)
        m = q1.characterise(ev, noise_per_minute=12, permutations=permutations, firmware_gap_ticks=2000)
        m.model, m.firmware, m.serial, m.simulated = "LIVE-TEST", "test 1", "T1", False
        # Test-only model for monitoring logic, never a physical-credit authorization.
        m.qualified = True
        _model["m"] = m
    return dataclasses.replace(_model["m"])


def wait(cond, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False
