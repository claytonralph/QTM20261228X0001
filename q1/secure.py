"""Best-effort protection of secret buffers: lock pages in RAM (no swapping) and wipe them after use.

Limits: Python can copy data (bytes objects, hashing, sockets) in ways that can't be wiped, so this reduces exposure
but can't guarantee no copy survives. Secrets are never logged or written to disk by Q1."""
import ctypes
import os
import sys


def _addr(buf):
    return ctypes.addressof((ctypes.c_char * len(buf)).from_buffer(buf))


def lock(buf):
    """Try to keep a bytearray out of swap. Returns True on success."""
    if not len(buf):
        return False
    try:
        if os.name == "nt":
            return bool(ctypes.windll.kernel32.VirtualLock(ctypes.c_void_p(_addr(buf)), ctypes.c_size_t(len(buf))))
        libc = ctypes.CDLL(None)
        return libc.mlock(ctypes.c_void_p(_addr(buf)), ctypes.c_size_t(len(buf))) == 0
    except Exception:
        return False


def zeroise(buf):
    if isinstance(buf, bytearray) and len(buf):
        ctypes.memset(_addr(buf), 0, len(buf))
