"""Q1 Entropy Pool: holds conditioned seeds in locked memory until they're consumed, and wipes them on
invalidation. Seeds are never logged, persisted or shown in repr."""
import threading
import time

from .secure import lock, zeroise


class InsufficientEntropy(Exception):
    """Not enough qualified physical entropy is available."""


class Pool:
    def __init__(self, capacity_seeds=64, seed_bytes=32):
        self.cap, self.size = capacity_seeds, seed_bytes
        self.mem = bytearray(capacity_seeds * seed_bytes)
        self.locked = lock(self.mem)
        self.slots, self.free = [], list(range(capacity_seeds))
        self.cond = threading.Condition()
        self.stats = dict(added=0, consumed=0, invalidated=0, dropped=0)

    def __repr__(self):
        return f"Pool({len(self.slots)} seeds, memory locked={self.locked})"

    def add(self, seed, info):
        with self.cond:
            if not self.free:                        # full: the oldest seed is wiped to make room
                self._wipe(self.slots.pop(0)[0]); self.stats["dropped"] += 1
            i = self.free.pop()
            self.mem[i * self.size:(i + 1) * self.size] = seed.ljust(self.size, b"\0")
            self.slots.append((i, len(seed), info))
            zeroise(seed)
            self.stats["added"] += 1
            self.cond.notify_all()

    def _wipe(self, i):
        self.mem[i * self.size:(i + 1) * self.size] = bytes(self.size)
        self.free.append(i)

    def take(self, timeout=0):
        """One seed as a bytearray (wipe it after use) plus its info. Waits up to timeout seconds."""
        end = time.monotonic() + timeout
        with self.cond:
            while not self.slots:
                left = end - time.monotonic()
                if left <= 0:
                    raise InsufficientEntropy("No qualified physical entropy available yet.")
                self.cond.wait(left)
            i, n, info = self.slots.pop(0)
            out = bytearray(self.mem[i * self.size:i * self.size + n])
            self._wipe(i)
            self.stats["consumed"] += 1
            return out, info

    def available(self):
        with self.cond:
            return len(self.slots)

    def invalidate(self, reason=""):
        with self.cond:
            for i, _, _ in self.slots:
                self._wipe(i)
            self.stats["invalidated"] += len(self.slots)
            self.slots = []
