"""Q1 Guardian: continuous health and integrity monitoring.

Critical failures stop physical entropy credit at once, invalidate unconsumed physical samples and seeds, and
require renewed qualification (a fresh start-up test). Warnings are reported but don't stop credit."""
import hashlib
import math
import os
import threading
import time
from collections import deque

from scipy import stats

from .events import Flag

STARTUP_SAMPLES = 1024           # SP 800-90B 4.3: start-up tests on at least 1024 samples
REPLAY_WINDOW = 32               # consecutive intervals hashed to spot replayed data
RATE_WINDOW = 200
PACE_TOLERANCE = 0.02            # device clock vs computer clock (a Uno's resonator is within 0.5%)
LOCK_AFTER = 3                   # critical failures within 24 hours before an operator must step in


class State:
    UNQUALIFIED, STARTUP, HEALTHY, FAILED, LOCKED = "unqualified", "startup", "healthy", "failed", "locked"


class Guardian:
    """Feed it every event (check()), heartbeat (heartbeat()) and connection status (status()).

    on_critical(reason) is called on every critical failure; the platform uses it to invalidate samples.
    check() returns True if this event may be credited."""
    def __init__(self, model, live=True, on_critical=None, on_warning=None, replay_store=None, log=None):
        self.m, self.live = model, live
        self.on_critical = on_critical or (lambda r: None)
        self.on_warning = on_warning or (lambda r: None)
        self.log = log or (lambda kind, msg: None)
        self.lock = threading.RLock()
        self.failures = deque()
        self.replay_store = replay_store
        self.seen = set()
        if replay_store and os.path.exists(replay_store):
            with open(replay_store, "rb") as f:
                d = f.read()
            self.seen = {d[i:i + 8] for i in range(0, len(d) - 7, 8)}
        self.state = State.UNQUALIFIED
        self.reason = "waiting for the device"
        self.counts = dict(events=0, credited=0, rejected=0, critical=0, warnings=0)
        self._reset_session()

    def _reset_session(self):
        self.rct_value, self.rct_count = None, 0
        self.apt_ref, self.apt_count, self.apt_n = None, 0, 0
        self.startup_n = 0
        self.prev_iv, self.same_iv = None, 0
        self.ivs = deque(maxlen=REPLAY_WINDOW)
        self.times = deque(maxlen=RATE_WINDOW + 1)
        self.odd_width = deque(maxlen=RATE_WINDOW)
        self.pace = None
        self.last_t = None
        self.pending_hashes = []

    # ---------- state changes
    def _critical(self, reason):
        with self.lock:
            now = time.time()
            self.failures.append(now)
            while self.failures and now - self.failures[0] > 86400:
                self.failures.popleft()
            self.counts["critical"] += 1
            self.state = State.LOCKED if len(self.failures) >= LOCK_AFTER else State.FAILED
            self.reason = reason
            self.log("critical", reason)
            self._reset_session()
        self.on_critical(reason)

    def _warn(self, reason):
        self.counts["warnings"] += 1
        self.log("warning", reason)
        self.on_warning(reason)

    def requalify(self, operator=False):
        """Start renewed qualification. A LOCKED guardian needs operator=True."""
        with self.lock:
            if self.state == State.LOCKED and not operator:
                return False
            if not self.m.qualified:
                self.state, self.reason = State.UNQUALIFIED, "the entropy model isn't qualified"
                return False
            if operator:
                self.failures.clear()
            self._reset_session()
            self.state, self.reason = State.STARTUP, "start-up health tests running"
            self.log("info", "renewed qualification started")
            return True

    def status(self, kind, message, info):
        """Connection status from the acquisition engine."""
        if kind == "running":
            if info is not None and self.live and not self.m.matches(info):
                return self._critical("the connected device doesn't match the qualified model (%s, %s)" % (
                    info.model, info.firmware))
            if self.state in (State.UNQUALIFIED, State.FAILED):
                self.requalify()
        elif kind in ("disconnected", "failed") and self.state in (State.STARTUP, State.HEALTHY):
            self._critical("device disconnected or communication corrupted: " + message)

    def heartbeat(self, device_ticks, host_s):
        """Device time must advance with the computer's clock. A mismatch means injected, replayed or corrupted data."""
        if self.pace is None:
            self.pace = (device_ticks, host_s)
            return
        dt_dev = (device_ticks - self.pace[0]) / self.m.clock_frequency_hz
        dt_host = host_s - self.pace[1]
        if dt_host >= 60:
            if abs(dt_dev / dt_host - 1) > PACE_TOLERANCE and self.live:
                self._critical("device time ran %.1f%% %s than the computer's clock: injected or replayed data?" % (
                    100 * abs(dt_dev / dt_host - 1), "faster" if dt_dev > dt_host else "slower"))
            self.pace = (device_ticks, host_s)

    # ---------- per event
    def check(self, e):
        """Run every per-event test. True if the event's sample may be credited."""
        with self.lock:
            self.counts["events"] += 1
            if self.state not in (State.STARTUP, State.HEALTHY):
                self.counts["rejected"] += 1
                return False
            m = self.m
            if self.live and e.quality_flags & (Flag.SIMULATED | Flag.REPLAYED):
                return self._fail("simulated or replayed events on a live source")
            if e.quality_flags & Flag.MISSING_BEFORE:
                return self._fail("the device reported lost events (buffer overflow)")
            if e.quality_flags & Flag.FIRST_AFTER_CONNECT:
                self.last_t = e.timestamp_ticks
            else:
                if self.last_t is not None and e.timestamp_ticks <= self.last_t:
                    return self._fail("time stamp rollback or repeat")
                iv = e.interval_ticks
                # frozen or repeated values: three identical intervals in a row
                self.same_iv = self.same_iv + 1 if iv == self.prev_iv else 0
                self.prev_iv = iv
                if self.same_iv >= 2:
                    return self._fail("frozen sensor: identical intervals repeating")
                # replayed data: the same run of intervals seen before, this session or any earlier one
                self.ivs.append(iv)
                if len(self.ivs) == REPLAY_WINDOW:
                    h = hashlib.sha256(b"".join(v.to_bytes(8, "little", signed=True) for v in self.ivs)).digest()[:8]
                    if h in self.seen:
                        return self._fail("a run of intervals repeated exactly: replayed or injected data")
                    self.seen.add(h)
                    self.pending_hashes.append(h)
                    if len(self.pending_hashes) >= 64:
                        self._save_hashes()
                self.last_t = e.timestamp_ticks
            # detection frequency within the characterised range
            self.times.append(e.timestamp_ticks)
            if len(self.times) == RATE_WINDOW + 1:
                d = (self.times[-1] - self.times[0]) / m.clock_frequency_hz
                k = RATE_WINDOW
                lo = stats.chi2.isf(1 - 1e-9, 2 * k) / 2 / d * 60
                hi = stats.chi2.isf(1e-9, 2 * k + 2) / 2 / d * 60
                if hi < m.rate_low_per_min or lo > m.rate_high_per_min:
                    return self._fail("detection rate %.1f/min is outside the characterised %.1f to %.1f/min" % (
                        k / d * 60, m.rate_low_per_min, m.rate_high_per_min))
            # pulse shape: unusual pulses are never credited
            odd = m.width_low_ticks >= 0 and e.width_ticks >= 0 and not (m.width_low_ticks <= e.width_ticks <= m.width_high_ticks)
            self.odd_width.append(odd)
            if odd and len(self.odd_width) == RATE_WINDOW and sum(self.odd_width) > RATE_WINDOW // 10:
                self._warn("more than 10% of recent pulses have an unusual shape")
                self.odd_width.clear()
            # SP 800-90B continuous health tests on the digitised sample
            x = (e.timestamp_ticks // m.step_ticks) % (1 << m.bits)
            if x == self.rct_value:
                self.rct_count += 1
                if self.rct_count >= m.rct_cutoff:
                    return self._fail("repetition count test failed")
            else:
                self.rct_value, self.rct_count = x, 1
            if self.apt_n == 0:
                self.apt_ref, self.apt_count = x, 1
            elif x == self.apt_ref:
                self.apt_count += 1
                if self.apt_count >= m.apt_cutoff:
                    return self._fail("adaptive proportion test failed")
            self.apt_n = (self.apt_n + 1) % m.apt_window
            # start-up: no credit until STARTUP_SAMPLES samples have passed
            if self.state == State.STARTUP:
                self.startup_n += 1
                if self.startup_n >= STARTUP_SAMPLES:
                    self.state, self.reason = State.HEALTHY, "healthy"
                    self.log("info", "start-up health tests passed")
                self.counts["rejected"] += 1
                return False
            if odd or e.quality_flags & Flag.WIDTH_LONG:
                self.counts["rejected"] += 1
                return False
            self.counts["credited"] += 1
            return True

    def _fail(self, reason):
        self.counts["rejected"] += 1
        self._critical(reason)
        return False

    def _save_hashes(self):
        if self.replay_store and self.pending_hashes:
            with open(self.replay_store, "ab") as f:
                f.write(b"".join(self.pending_hashes))
        self.pending_hashes = []

    def close(self):
        with self.lock:
            self._save_hashes()

    def snapshot(self):
        return dict(state=self.state, reason=self.reason, rct_cutoff=self.m.rct_cutoff, apt_cutoff=self.m.apt_cutoff,
                    apt_window=self.m.apt_window, startup_progress=self.startup_n, **self.counts)
