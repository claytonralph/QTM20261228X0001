"""Local distribution service: a named pipe on Windows, a Unix socket on Linux. No network port.

Clients authenticate with a random key kept in the user's Q1 folder (readable only by that user on Linux).
Messages are JSON (never pickle). Served bytes are never logged."""
import base64
import json
import os
import sys
import threading
from multiprocessing.connection import Client as _Client, Listener

from .pool import InsufficientEntropy
from .gates import IPC_REASON
from .platform import ModeError, default_dir

PROTOCOL = 1


def address(data_dir=None, name="q1"):
    if sys.platform == "win32":
        return r"\\.\pipe\%s-%s" % (name, os.environ.get("USERNAME", "user"))
    return os.path.join(data_dir or default_dir(), name + ".sock")


def family():
    return "AF_PIPE" if sys.platform == "win32" else "AF_UNIX"


def authkey(data_dir=None, create=False):
    path = os.path.join(data_dir or default_dir(), "authkey")
    if create and not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(os.urandom(32))
    with open(path, "rb") as f:
        return f.read()


class Server:
    def __init__(self, platform, data_dir=None, name="q1"):
        raise ModeError(IPC_REASON)

    def serve_forever(self):
        while not self.stopping:
            try:
                conn = self.listener.accept()
            except Exception:
                if self.stopping:
                    break
                continue
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        with conn:
            while True:
                try:
                    req = json.loads(conn.recv_bytes(65536))
                except (EOFError, OSError, ValueError):
                    return
                conn.send_bytes(json.dumps(self._answer(req)).encode())

    def _answer(self, req):
        op = req.get("op")
        try:
            if op == "hello":
                return dict(ok=True, protocol=PROTOCOL, mode=self.p.mode)
            if op == "status":
                return dict(ok=True, status=self.p.status())
            if op in ("random", "seed", "lab"):
                n = int(req.get("n", 32))
                if op == "random":
                    data, meta = self.p.random_bytes(n, bool(req.get("require_physical")), float(req.get("timeout", 0)))
                elif op == "seed":
                    data, meta = self.p.seed(n * 8, float(req.get("timeout", 0)))
                else:
                    data, meta = self.p.lab_bytes(n)
                return dict(ok=True, data=base64.b64encode(data).decode(), meta=meta)
            if op == "requalify":
                return dict(ok=self.p.requalify(operator=True))
            return dict(ok=False, error="unknown request")
        except (ModeError, InsufficientEntropy, ValueError) as e:
            return dict(ok=False, error=str(e), kind=type(e).__name__)

    def close(self):
        self.stopping = True
        try:
            self.listener.close()
        except Exception:
            pass
