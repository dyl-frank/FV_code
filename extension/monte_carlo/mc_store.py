"""One common results file for Monte Carlo runs, written by many workers on many nodes at once.

Layout of results/mc_samples.bin:
    b"MCTSUNA1", uint64 header length H, JSON header padded with spaces to H bytes in total
        {config, names (gauges), t_grid, params, dtype}
    then fixed-size binary records, one per sample (numpy structured dtype given in the header).

Writers append under a POSIX lock on the file itself (fcntl.lockf). On NFSv4 the lock is kept by
the server, so it works across nodes, and it is released if the process or node dies. The number
of records follows from the file size; a record cut off by a crash is dropped by the next writer.
Readers need no lock: they read the whole records present when they open the file.

    from mc_store import read
    header, rec = read("results/mc_samples.bin")     # rec: structured array, rec["eta_max"] (n, ngauge)
"""
import fcntl
import json
import os
import struct
from contextlib import contextmanager
from pathlib import Path

import numpy as np

FILENAME = "mc_samples.bin"
MAGIC = b"MCTSUNA1"
ALIGN = 4096
QOIS = ["eta_max", "eta_min", "amp", "t_arrival", "eta_ts", "uplift_max", "subsidence_min"]
KEYS = ["job", "task", "session", "worker", "k"]   # SeedSequence(config.seed, spawn_key=(job, task, session, worker, k))


def record_dtype(params, ngauge, nt):
    return np.dtype([(k, "<i8") for k in KEYS]
                    + [("ok", "i1"), ("runtime", "<f8"), ("error", "S120")]
                    + [(p, "<f8") for p in params]
                    + [(q, "<f8", (ngauge,)) for q in ("eta_max", "eta_min", "amp", "t_arrival")]
                    + [("eta_ts", "<f4", (ngauge, nt)), ("uplift_max", "<f8"), ("subsidence_min", "<f8")])


def _dtype_to_json(dt):
    return [[n, dt.fields[n][0].base.str, list(dt.fields[n][0].shape)] for n in dt.names]


def _dtype_from_json(js):
    return np.dtype([(n, t, tuple(s)) for n, t, s in js])


def make_header(config, names, t_grid, params, dtype):
    return dict(config=config, names=list(names), t_grid=[float(t) for t in t_grid],
                params=list(params), dtype=_dtype_to_json(dtype))


def _encode(header):
    body = json.dumps(header).encode()
    H = -(-(16 + len(body)) // ALIGN) * ALIGN
    return MAGIC + struct.pack("<Q", H) + body + b" " * (H - 16 - len(body))


def _decode(head16, read_rest):
    if head16[:8] != MAGIC:
        raise ValueError("not a Monte Carlo results file")
    H = struct.unpack("<Q", head16[8:16])[0]
    h = json.loads(read_rest(H - 16))
    h["dtype_np"], h["header_bytes"] = _dtype_from_json(h["dtype"]), H
    return h


def read_header(path):
    with open(path, "rb") as f:
        return _decode(f.read(16), f.read)


def read(path, max_records=None):
    """(header dict, structured array of all complete records, or of the first max_records)."""
    with open(path, "rb") as f:
        h = _decode(f.read(16), f.read)
        dt, H = h["dtype_np"], h["header_bytes"]
        n = (os.fstat(f.fileno()).st_size - H) // dt.itemsize
        if max_records is not None:
            n = min(n, int(max_records))
        f.seek(H)
        return h, np.fromfile(f, dtype=dt, count=n)


def count(path):
    """Number of complete records, from the file size (cheap, no records read)."""
    h = read_header(path)
    return (os.path.getsize(path) - h["header_bytes"]) // h["dtype_np"].itemsize


def compare(stored, wanted):
    """Differences between a stored and a requested header (empty dict if compatible)."""
    keys = ("config", "names", "t_grid", "params", "dtype")
    stored = dict(stored, config=legacy_config(stored.get("config")))
    return {k: (stored.get(k), wanted[k]) for k in keys if json.loads(json.dumps(stored.get(k))) != wanted[k]}


def legacy_config(cfg):
    """Settings of files written before the spatial order was recorded: those were all first order."""
    if isinstance(cfg, dict) and "order" not in cfg:
        cfg = dict(cfg, order=1)
    return cfg


class Store:
    """Append-only writer. Creates the file with `header` if it is new, else checks that it matches."""

    def __init__(self, path, header):
        self.path = Path(path)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        self.dtype = _dtype_from_json(header["dtype"])
        with self.locked():
            if os.fstat(self.fd).st_size == 0:
                os.pwrite(self.fd, _encode(header), 0)
                os.fsync(self.fd)
            stored = _decode(os.pread(self.fd, 16, 0), lambda m: os.pread(self.fd, m, 16))
            diff = compare(stored, header)
            if diff:
                raise ValueError(f"{self.path} was written with other settings: "
                                 + ", ".join(f"{k}: stored {a!r} != requested {b!r}" for k, (a, b) in diff.items()))
            self.H = stored["header_bytes"]

    @contextmanager
    def locked(self):
        fcntl.lockf(self.fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(self.fd, fcntl.LOCK_UN)

    def _count(self):
        """Number of complete records; drops a partial record left by a crashed writer. Call locked."""
        n, rest = divmod(os.fstat(self.fd).st_size - self.H, self.dtype.itemsize)
        if rest:
            os.ftruncate(self.fd, self.H + n * self.dtype.itemsize)
        return n

    def read_all(self):
        with self.locked():
            n = self._count()
            return np.frombuffer(os.pread(self.fd, n * self.dtype.itemsize, self.H), dtype=self.dtype, count=n)

    def append(self, rec):
        rec = np.ascontiguousarray(rec, dtype=self.dtype)
        with self.locked():
            n = self._count()
            os.pwrite(self.fd, rec.tobytes(), self.H + n * self.dtype.itemsize)
            os.fsync(self.fd)

    def close(self):
        os.close(self.fd)
