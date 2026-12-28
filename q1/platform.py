"""The Q1 platform: acquisition, storage, Guardian, Conditioner, Pool and Distribution in one object, in one of four
modes. Use it in-process, or run it as a service (q1.service) and connect from other programs with q1.connect()."""
import json
import os
import socket
import threading
import time

from .acquisition import Acquisition
from .characterise import Model
from .conditioner import Conditioner
from .drbg import HmacDrbg, MAX_REQUEST
from .events import Flag
from .guardian import Guardian, State
from .pool import InsufficientEntropy, Pool
from .secure import zeroise
from . import storage
from .gates import PHYSICAL_REASON


class Mode:
    SCIENTIFIC = "scientific"     # record and analyse; no entropy output, no entropy claims
    QUANTUM = "quantum"           # conditioned physical entropy only, after qualification
    HYBRID = "hybrid"             # SP 800-90A DRBG seeded with physical + OS entropy; OS-only fallback is labelled
    LABORATORY = "laboratory"     # simulated or replayed data only; output is marked synthetic, never for keys
    ALL = (SCIENTIFIC, QUANTUM, HYBRID, LABORATORY)


class ModeError(Exception):
    pass


def default_dir():
    return os.path.join(os.path.expanduser("~"), "Q1")


class Platform:
    """mode: one of Mode.ALL. make_driver: a function returning a new Driver (called at every (re)connection).
    model: a qualified Model (required for quantum and hybrid). data_dir: where recordings and logs go."""

    RESEED_BYTES = 1 << 20            # hybrid: reseed after 1 MiB of output ...
    RESEED_SECONDS = 600              # ... or 10 minutes, whichever comes first

    def __init__(self, mode, make_driver, model=None, data_dir=None, record_format=".q1ev", seed_bits=256,
                 hash_name="sha256", rotate_s=3600, reconnect=True):
        if mode not in Mode.ALL:
            raise ModeError("Unknown mode: %s" % mode)
        if mode in (Mode.QUANTUM, Mode.HYBRID):
            raise ModeError(PHYSICAL_REASON)
        if mode == Mode.LABORATORY and (model is None or not model.simulated):
            raise ModeError("Laboratory mode requires a synthetic/replayed model.")
        self.mode, self.make_driver, self.model = mode, make_driver, model
        self.dir = data_dir or default_dir()
        os.makedirs(os.path.join(self.dir, "recordings"), exist_ok=True)
        self.format, self.rotate_s = record_format, rotate_s
        self.lock = threading.RLock()
        self.writer, self.writer_started, self.info = None, 0, None
        self.conn_status = ("stopped", "", None)
        self.log_path = os.path.join(self.dir, "q1-log.jsonl")
        live = mode != Mode.LABORATORY
        self.guardian = None
        if model is not None and mode == Mode.LABORATORY:
            self.guardian = Guardian(model, live=live, on_critical=self._critical, log=self._log,
                                     replay_store=os.path.join(self.dir, "replay-hashes.bin") if live else None)
            self.pool = Pool(seed_bytes=seed_bits // 8)
            self.conditioner = Conditioner(model, seed_bits, hash_name, on_seed=self.pool.add,
                                           experimental=mode == Mode.LABORATORY)
        else:
            self.pool, self.conditioner = Pool(1), None
        self.drbg, self.drbg_physical, self.drbg_bytes, self.drbg_time = None, False, 0, 0
        self.acq = Acquisition(make_driver, self._event, self._status, self._heartbeat, reconnect=reconnect)
        self.started = None

    # ---------- logging (never secrets)
    def _log(self, kind, msg):
        rec = dict(time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), kind=kind, message=msg)
        with self.lock, open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ---------- acquisition callbacks
    def _status(self, kind, msg, info):
        self.conn_status = (kind, msg, info)
        self._log("device", f"{kind}: {msg}")
        if kind == "running":
            if self.mode != Mode.LABORATORY and info.simulated:
                self._log("critical", "simulated or replay driver refused outside laboratory mode")
                self.acq.stop_flag.set()
                return
            if self.mode == Mode.LABORATORY and not info.simulated:
                self._log("critical", "laboratory mode accepts only simulated or replayed data")
                self.acq.stop_flag.set()
                return
            self.info = info
            self._open_writer(info)
        elif kind in ("disconnected", "stopped", "failed"):
            self._close_writer()
        if self.guardian:
            self.guardian.status(kind, msg, info)

    def _heartbeat(self, ticks, host_s):
        if self.guardian:
            self.guardian.heartbeat(ticks, host_s)

    def _event(self, e):
        with self.lock:
            if self.writer:
                if time.time() - self.writer_started > self.rotate_s:
                    self._close_writer(); self._open_writer(self.info)
                self.writer.write(e)
                self._flush_due = True
        if self.guardian and self.guardian.check(e) and self.mode in (Mode.QUANTUM, Mode.HYBRID, Mode.LABORATORY):
            self.conditioner.add(e)

    def _open_writer(self, info):
        with self.lock:
            self._seg = getattr(self, "_seg", 0) + 1
            name = time.strftime("%Y%m%d-%H%M%S") + "-%03d-" % (self._seg % 1000) + "".join(c if c.isalnum() or c in "-_" else "_" for c in info.model)[:80] + self.format
            self.writer = storage.writer(os.path.join(self.dir, "recordings", name), storage.meta_for(info, mode=self.mode))
            self.writer_started = time.time()

    def _close_writer(self):
        with self.lock:
            if self.writer:
                self.writer.close()
                self.writer = None

    def _critical(self, reason):
        """Guardian critical failure: stop crediting, invalidate unconsumed physical samples and seeds."""
        if self.conditioner:
            self.conditioner.invalidate(reason)
        self.pool.invalidate(reason)
        with self.lock:
            if self.drbg and self.drbg_physical:      # its physical seed may be affected: reseed from the OS only
                self.drbg.reseed(os.urandom(48), b"Q1 guardian invalidation")
                self.drbg_physical = False
        self._log("critical", "physical entropy invalidated: " + reason)

    # ---------- lifecycle
    def start(self):
        self.started = time.time()
        self._log("info", f"Q1 started in {self.mode} mode")
        self.acq.start()
        self._flusher = threading.Thread(target=self._flush_loop, daemon=True)
        self._flusher.start()
        return self

    def _flush_loop(self):
        while not self.acq.stop_flag.is_set():
            time.sleep(1)
            with self.lock:
                if self.writer:
                    self.writer.flush()

    def stop(self):
        self.acq.stop()
        self._close_writer()
        if self.guardian:
            self.guardian.close()
        self.pool.invalidate("shutdown")
        if self.drbg:
            self.drbg.destroy()
        self._log("info", "Q1 stopped")

    # ---------- distribution
    def status(self):
        g = self.guardian.snapshot() if self.guardian else dict(state="n/a (no model)")
        kind, msg, info = self.conn_status
        return dict(mode=self.mode, device=dict(state=kind, message=msg, source=info.source if info else None,
                                                firmware=info.firmware if info else None),
                    guardian=g, pool=dict(seeds=self.pool.available(), memory_locked=self.pool.locked, **self.pool.stats),
                    ledger=self.conditioner.ledger.snapshot() if self.conditioner else None,
                    drbg=dict(instantiated=self.drbg is not None, physical=self.drbg_physical) if self.drbg or
                    self.mode == Mode.HYBRID else None,
                    model=dict(h_sample=self.model.h_sample, qualified=self.model.qualified,
                               noise_per_minute=self.model.noise_per_minute) if self.model else None,
                    uptime_s=round(time.time() - self.started, 1) if self.started else 0)

    def _physical_ok(self):
        return self.guardian is not None and self.guardian.state == State.HEALTHY

    def random_bytes(self, n, require_physical=False, timeout=0):
        raise ModeError(PHYSICAL_REASON)

    def _quantum(self, n, timeout):
        raise ModeError(PHYSICAL_REASON)

    def _hybrid(self, n, require_physical, timeout):
        raise ModeError(PHYSICAL_REASON)

    def lab_bytes(self, n):
        """Laboratory mode: conditioned output from simulated or replayed data. SYNTHETIC, never for keys."""
        if self.mode != Mode.LABORATORY:
            raise ModeError("lab_bytes() is only for laboratory mode.")
        if type(n) is not int or not 1 <= n <= self.pool.size:
            raise ValueError("Request must fit one synthetic seed.")
        seed, info = self.pool.take(0)
        res = bytes(seed[:n]); zeroise(seed)
        return res, dict(mode=self.mode, synthetic=True, sources=["synthetic:" + (self.info.source if self.info else "?")])

    def seed(self, bits=256, timeout=0):
        """One conditioned physical seed (quantum mode), for seeding your own DRBG."""
        if self.mode != Mode.QUANTUM:
            raise ModeError("Seeds are handed out in quantum mode only.")
        return self.random_bytes(bits // 8, timeout=timeout)

    def requalify(self, operator=True):
        return self.guardian.requalify(operator) if self.guardian else False
