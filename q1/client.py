"""The Q1 SDK for your own programs:

    import q1
    with q1.connect() as qrng:
        key = qrng.random_bytes(32)                       # hybrid or quantum service
        key, meta = qrng.random_bytes(32, info=True)      # meta says where it came from
        key = qrng.random_bytes(32, require_physical=True)  # refuse an OS-only fallback
        print(qrng.status()["guardian"]["state"])

LABORATORY USE ONLY under the EVA-GENESIS directives: don't use Q1 output to protect real information."""
import base64
import json
from multiprocessing.connection import Client as _Client

from .pool import InsufficientEntropy
from .platform import ModeError
from .service import address, authkey, family


class Q1Error(Exception):
    pass


class Client:
    def __init__(self, data_dir=None, name="q1"):
        try:
            self.c = _Client(address(data_dir, name), family(), authkey=authkey(data_dir))
        except FileNotFoundError:
            raise Q1Error("The Q1 service isn't running (start it with: q1 run).") from None
        except ConnectionRefusedError:
            raise Q1Error("The Q1 service isn't answering.") from None
        hello = self._call(op="hello")
        self.mode = hello["mode"]

    def _call(self, **req):
        self.c.send_bytes(json.dumps(req).encode())
        r = json.loads(self.c.recv_bytes())
        if not r.get("ok"):
            kind = r.get("kind")
            raise (InsufficientEntropy if kind == "InsufficientEntropy" else ModeError if kind == "ModeError"
                   else Q1Error)(r.get("error", "request failed"))
        return r

    def random_bytes(self, n=32, require_physical=False, timeout=0, info=False):
        r = self._call(op="random", n=n, require_physical=require_physical, timeout=timeout)
        data = base64.b64decode(r["data"])
        return (data, r["meta"]) if info else data

    def seed(self, bits=256, timeout=0, info=False):
        r = self._call(op="seed", n=bits // 8, timeout=timeout)
        data = base64.b64decode(r["data"])
        return (data, r["meta"]) if info else data

    def lab_bytes(self, n=32):
        r = self._call(op="lab", n=n)
        return base64.b64decode(r["data"]), r["meta"]

    def status(self):
        return self._call(op="status")["status"]

    def requalify(self):
        return self._call(op="requalify")["ok"]

    def close(self):
        self.c.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def connect(data_dir=None, name="q1"):
    """Connect to the Q1 service on this computer."""
    return Client(data_dir, name)
