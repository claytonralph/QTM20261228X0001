"""Event storage: Q1 binary (compact, check-summed, crash tolerant), CSV and JSON lines.

Binary layout, little-endian:
  file header  b"Q1EV", uint16 version=1, uint32 n, then n bytes of UTF-8 JSON metadata (device, clock, start time)
  blocks       b"BLK1", uint32 count, count records, uint32 CRC-32 of the records
  record       uint64 event_id, uint64 timestamp_ticks, int64 interval_ticks, int32 width_ticks, uint32 quality_flags
A block cut short by a crash or power loss is ignored when reading; everything before it is kept.
"""
import csv
import threading
import json
import os
import struct
import time
import zlib

from .events import Event

REC = struct.Struct("<QQqiI")
FIELDS = ["event_id", "timestamp_ticks", "interval_ticks", "clock_frequency_hz", "source", "timestamp_origin",
          "quality_flags", "width_ticks"]


def meta_for(info, **extra):
    m = dict(model=info.model, firmware=info.firmware, serial=info.serial, port=info.port,
             clock_frequency_hz=info.clock_frequency_hz, timestamp_origin=info.timestamp_origin,
             measures_width=info.measures_width, reports_missing=info.reports_missing, simulated=info.simulated,
             source=info.source, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), q1_format=1)
    m.update(extra)
    return m


class BinaryWriter:
    """Appends events in check-summed blocks. flush() writes the pending block; call it at least once a second."""
    def __init__(self, path, meta, block=64):
        j = json.dumps(meta,allow_nan=False).encode()
        if not 0<len(j)<=1024*1024:raise ValueError("Invalid event metadata extent")
        if type(block) is not int or not 1<=block<=1000000:raise ValueError("Invalid event block size")
        self.f = open(path, "xb")
        try:self.f.write(b"Q1EV" + struct.pack("<HI", 1, len(j)) + j)
        except BaseException:
            self.f.close()
            raise
        self.pending, self.block, self.path, self.lock = [], block, path, threading.RLock()

    def write(self, e):
        with self.lock:
            self.pending.append(REC.pack(e.event_id, e.timestamp_ticks, e.interval_ticks, e.width_ticks, e.quality_flags))
            if len(self.pending) >= self.block:
                self.flush()

    def flush(self):
        with self.lock:
            self._flush()

    def _flush(self):
        if self.pending:
            body = b"".join(self.pending)
            self.f.write(b"BLK1" + struct.pack("<I", len(self.pending)) + body + struct.pack("<I", zlib.crc32(body)))
            self.f.flush()
            os.fsync(self.f.fileno())
            self.pending = []

    def close(self):
        with self.lock:
            if self.f.closed:return
            try:self._flush()
            finally:self.f.close()


class CsvWriter:
    def __init__(self, path, meta):
        self.f = open(path, "x", newline="")
        self.w = csv.writer(self.f)
        self.lock = threading.Lock()
        self.w.writerow(FIELDS)
        with open(path + ".meta.json", "w") as m:
            json.dump(meta, m, indent=1)

    def write(self, e):
        with self.lock:
            self.w.writerow([getattr(e, k) for k in FIELDS])

    def flush(self):
        with self.lock:
            self.f.flush()

    def close(self):
        with self.lock:
            self.f.close()


class JsonWriter:
    def __init__(self, path, meta):
        self.f = open(path, "x")
        self.f.write(json.dumps({"meta": meta}) + "\n")
        self.lock = threading.Lock()

    def write(self, e):
        with self.lock:
            self.f.write(e.to_json() + "\n")

    def flush(self):
        with self.lock:
            self.f.flush()

    def close(self):
        with self.lock:
            self.f.close()


WRITERS = {".q1ev": BinaryWriter, ".csv": CsvWriter, ".jsonl": JsonWriter}


def writer(path, meta):
    ext = os.path.splitext(path)[1].lower()
    if ext not in WRITERS:
        raise ValueError("Use .q1ev (binary), .csv or .jsonl.")
    return WRITERS[ext](path, meta)


def read_events(path, *, max_events=None):
    """(metadata, list of Event) from any supported file. Damaged trailing data is ignored and reported in
    metadata['read_warning']."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".q1ev":
        return _read_binary(path,max_events=max_events)
    if ext == ".csv":
        meta = {}
        if os.path.exists(path + ".meta.json"):
            with open(path + ".meta.json", encoding="utf-8") as mf: meta = json.load(mf)
        with open(path, newline="") as f:
            ev = [Event(int(r["event_id"]), int(r["timestamp_ticks"]), int(r["interval_ticks"]),
                        int(r["clock_frequency_hz"]), r["source"], r["timestamp_origin"], int(r["quality_flags"]),
                        int(r["width_ticks"])) for r in csv.DictReader(f)]
        if ev and "clock_frequency_hz" not in meta:
            meta["clock_frequency_hz"] = ev[0].clock_frequency_hz
        return meta, ev
    if ext == ".jsonl":
        with open(path) as f:
            meta = json.loads(f.readline())["meta"]
            return meta, [Event(**json.loads(l)) for l in f if l.strip()]
    if ext == ".txt":
        return _read_genesis_txt(path)
    raise ValueError("Unknown file type: " + path)


def _read_binary(path, *, max_events=None):
    with open(path, "rb") as f: data = f.read()
    if len(data) < 10 or data[:4] != b"Q1EV":
        raise ValueError(f"{path} isn't a Q1 binary event file.")
    ver, n = struct.unpack_from("<HI", data, 4)
    if ver != 1 or not 0 < n <= 1024 * 1024 or 10 + n > len(data):
        raise ValueError("Invalid Q1EV header version or metadata length")
    def pairs(items):
        result={}
        for k,v in items:
            if k in result:raise ValueError("Duplicate event metadata")
            result[k]=v
        return result
    def invalid(value):raise ValueError("Non-finite event metadata")
    try:
        meta = json.loads(data[10:10 + n],object_pairs_hook=pairs,parse_constant=invalid)
        if not isinstance(meta,dict):raise ValueError("Event metadata must be an object")
    except ValueError:
        raise ValueError(f"{path}: the file header is damaged.") from None
    pos, ev = 10 + n, []
    src, clk, origin = meta.get("source", ""), int(meta["clock_frequency_hz"]), meta.get("timestamp_origin", "device")
    while pos < len(data):
        if data[pos:pos + 4] != b"BLK1" or pos + 8 > len(data):
            meta["read_warning"] = "damaged data at byte %d ignored" % pos; break
        (count,) = struct.unpack_from("<I", data, pos + 4)
        if not 0 < count <= 1000000:
            meta["read_warning"] = "invalid block count"; break
        end = pos + 8 + count * REC.size
        if end + 4 > len(data):
            meta["read_warning"] = "incomplete last block ignored (probably cut off by a crash)"; break
        body = data[pos + 8:end]
        if zlib.crc32(body) != struct.unpack_from("<I", data, end)[0]:
            meta["read_warning"] = "block at byte %d failed its checksum and was ignored" % pos; break
        if max_events is not None and len(ev)+count>max_events:raise ValueError("Event count exceeds archive limit")
        for i, t, iv, w, fl in REC.iter_unpack(body):
            ev.append(Event(i, t, iv, clk, src, origin, fl, w))
        pos = end + 4
    return meta, ev


def _read_genesis_txt(path):
    """GENESIS-QRNG .txt recordings (qlab.py, the browser app, genesis-qrng)."""
    ts, ws, sim, prev, base = [], [], False, None, 0
    for line in open(path, encoding="ascii", errors="replace"):
        s = line.strip()
        if not s:
            continue
        if s.startswith("#W "):
            ws.append(int(s[3:], 16)); continue
        if s.startswith("#"):
            sim |= "SIMULATED" in s
            if "LOST" in s: raise ValueError(f"{path}: events were lost.")
            continue
        v = int(s, 16)
        if prev is not None and v < prev: base += 2**32
        prev = v; ts.append(base + v)
    if len(ws) != len(ts): ws = [-1] * len(ts)
    src = "GENESIS-ARDUINO-UNO" + (" (simulated)" if sim else "")
    ev = [Event(i, t, t - ts[i - 1] if i else -1, 2_000_000, src, "device", (32 if sim else 0) | (0 if i else 1), w)
          for i, (t, w) in enumerate(zip(ts, ws))]
    return dict(model="GENESIS-ARDUINO-UNO", firmware="GENESIS-QRNG", clock_frequency_hz=2_000_000, source=src,
                simulated=sim, measures_width=ws[:1] != [-1]), ev
