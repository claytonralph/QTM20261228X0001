"""Q1 Conditioner: turns healthy physical samples into full-entropy seeds, with a conservative entropy budget.

Input to the hash (raw sample processing): for each credited event, its full device time stamp (8 bytes) and pulse
width (4 bytes), little-endian, after a domain-separation header. Only the digitised low bits are credited, at the
model's assessed min-entropy per sample, halved (SAFETY), and only for certain-decay events.

Output: SHA-256 or SHA-512 (SP 800-90B vetted conditioning functions), truncated to 128 or 256 bits. A seed is
released only when the credited input entropy is at least seed_bits + 64 (the SP 800-90C full-entropy condition).
SHAKE256 is available for experimental comparison only and never feeds live seeds."""
import hashlib
import math
import struct
import threading
import time

from .secure import zeroise
from .events import Flag
from .gates import PHYSICAL_REASON

DOMAIN = b"Q1-CONDITIONER-v1"
HASHES = {"sha256": (hashlib.sha256, 256), "sha512": (hashlib.sha512, 512)}


def vetted_output_entropy(n_in, n_out, n_w, h_in):
    """SP 800-90B 3.1.5.1.2 output entropy of a vetted conditioning function, in the form valid when n_in >> n_out
    (here n_in is thousands of bits): returns min-entropy of the output in bits."""
    n = min(n_out, n_w)
    p_high = 2.0 ** -h_in
    psi = 2.0 ** -n * (1 - p_high) + p_high
    omega = 2.0 ** -n + math.sqrt(2 * n * math.log(2)) * 2.0 ** (-(n_in + n) / 2)
    return min(float(n_out), -math.log2(max(psi, omega)))


class Ledger:
    """Entropy accounting. Every credited bit is counted once; nothing secret is recorded."""
    def __init__(self):
        self.events_in = self.events_credited = self.seeds = self.seed_bits = 0
        self.bits_credited = self.bits_invalidated = self.bits_conditioned = 0.0
        self.invalidations = []

    def snapshot(self):
        return dict(events_in=self.events_in, events_credited=self.events_credited,
                    bits_credited=round(self.bits_credited, 1), bits_conditioned=round(self.bits_conditioned, 1),
                    bits_invalidated=round(self.bits_invalidated, 1), seeds=self.seeds, seed_bits=self.seed_bits,
                    invalidations=self.invalidations[-20:])


class Conditioner:
    def __init__(self, model, seed_bits=256, hash_name="sha256", on_seed=None, experimental=False):
        if not experimental or not model.simulated:
            raise ValueError(PHYSICAL_REASON + " Synthetic conditioning only.")
        if seed_bits not in (128, 256):
            raise ValueError("Seed size must be 128 or 256 bits.")
        if hash_name == "shake256" and not experimental:
            raise ValueError("SHAKE256 is for experimental comparison only.")
        self.m, self.seed_bits, self.hash_name = model, seed_bits, hash_name
        self.on_seed = on_seed or (lambda seed, info: None)
        self.ledger, self.lock = Ledger(), threading.Lock()
        self.buf, self.n = bytearray(), 0
        self.need = model.events_needed(seed_bits + 64)

    def add(self, e):
        """Add one event that the Guardian approved for credit."""
        if not e.quality_flags & (Flag.SIMULATED | Flag.REPLAYED):
            raise ValueError("Unlabelled event refused by synthetic conditioner")
        with self.lock:
            self.ledger.events_in += 1
            self.buf += struct.pack("<QI", e.timestamp_ticks, e.width_ticks & 0xFFFFFFFF)
            self.n += 1
            if self.need and self.n >= self.need:
                self._emit()

    def _emit(self):
        h_in = self.m.credit(self.n)
        if h_in < self.seed_bits + 64:
            return
        header = DOMAIN + struct.pack("<HHII", self.seed_bits, self.m.bits, self.m.step_ticks, self.n)
        if self.hash_name == "shake256":
            seed = bytearray(hashlib.shake_256(header + self.buf).digest(self.seed_bits // 8))
            n_w = self.seed_bits
        else:
            fn, n_w = HASHES[self.hash_name]
            seed = bytearray(fn(header + self.buf).digest()[:self.seed_bits // 8])
        info = dict(seed_bits=self.seed_bits, events=self.n, credited_input_bits=round(h_in, 1), hash=self.hash_name,
                    output_entropy_bits=round(vetted_output_entropy(len(self.buf) * 8, self.seed_bits, n_w, h_in), 3),
                    experimental=True, synthetic=True, time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.ledger.events_credited += self.n
        self.ledger.bits_credited += h_in
        self.ledger.bits_conditioned += self.seed_bits
        self.ledger.seeds += 1
        self.ledger.seed_bits += self.seed_bits
        zeroise(self.buf)
        self.buf, self.n = bytearray(), 0
        self.on_seed(seed, info)

    def invalidate(self, reason):
        """Discard unconditioned samples (Guardian critical failure)."""
        with self.lock:
            lost = self.m.credit(self.n)
            self.ledger.bits_invalidated += lost
            self.ledger.invalidations.append(dict(reason=reason, events=self.n, bits=round(lost, 1),
                                                  time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            zeroise(self.buf)
            self.buf, self.n = bytearray(), 0
