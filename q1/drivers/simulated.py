"""Simulated detector, for practice, tests and laboratory mode. Every event it makes is flagged SIMULATED.
Fault injection supports Guardian testing."""
import math
import random
import time

from ..events import DeviceInfo
from .base import Disconnected, Driver, Heartbeat, Pulse


class Simulated(Driver):
    """Poisson pulses at `per_minute`, with a non-paralysable dead time, on a `clock_hz` clock.

    speed: None returns at once; 1.0 is real time. seed: fixed for reproducible laboratory runs.
    fault: None, or one of 'frozen', 'stuck_bits', 'burst', 'rate_jump', 'disconnect', 'lost', 'rollback',
    'periodic', 'replay', applied after `fault_after` pulses."""
    def __init__(self, per_minute=20.0, clock_hz=2_000_000, dead_s=0.001, seed=None, speed=None,
                 fault=None, fault_after=0, width_ticks=300, heartbeat_every_s=1.0):
        self.rate, self.clock, self.dead = per_minute / 60, clock_hz, dead_s
        self.rng = random.Random(seed) if seed is not None else random.SystemRandom()
        self.speed, self.fault, self.fault_after, self.width = speed, fault, fault_after, width_ticks
        self.hb_every, self.seed = heartbeat_every_s, seed

    def open(self):
        self.info = DeviceInfo("SIMULATED", "q1-sim 1", "seed%s" % self.seed if self.seed is not None else "",
                               "simulated", self.clock, measures_width=True, reports_missing=True, heartbeat=True,
                               simulated=True, max_width_ticks=0xFFFF)
        self.t = self.rng.getrandbits(32)
        self.n, self.next_hb, self.queue, self.history = 0, self.t + self.hb_every * self.clock, [], []
        return self

    def _gap(self):
        r = self.rate * (5 if self.fault == "rate_jump" and self.n >= self.fault_after else 1)
        return self.dead + self.rng.expovariate(r)

    def read(self, timeout=0.5):
        if self.queue:
            return self.queue.pop(0)
        on = bool(self.fault) and self.n >= self.fault_after
        if on and self.fault == "disconnect":
            raise Disconnected("Simulated disconnection.")
        if on and self.fault == "rollback":
            from .base import Corrupted
            raise Corrupted("Time stamp went backwards (rollback or garbled data).")
        gap = self._gap()
        if on and self.fault == "periodic":              # pulses locked to a 50 Hz grid
            gap = max(self.dead, round(gap * 50) / 50)
        if on and self.fault == "burst" and self.rng.random() < 0.5:
            gap = self.dead + self.rng.expovariate(1 / 0.003)
        dt = int(gap * self.clock)
        if on and self.fault == "frozen":                # the same interval over and over
            dt = self.history[-1]
        if on and self.fault == "replay":                # an earlier stretch of intervals, injected again
            dt = self.history[(self.n - self.fault_after) % min(200, self.fault_after)]
        self.history.append(dt)
        if self.speed:
            time.sleep(dt / self.clock / self.speed)
        new_t = self.t + dt
        if on and self.fault == "stuck_bits":            # low four bits stuck at zero
            new_t = new_t >> 4 << 4
        while self.next_hb < new_t:
            self.queue.append(Heartbeat(int(self.next_hb)))
            self.next_hb += self.hb_every * self.clock
        self.t = new_t
        self.n += 1
        self.queue.append(Pulse(self.t, self.width + self.rng.randrange(5), on and self.fault == "lost"))
        return self.queue.pop(0)
