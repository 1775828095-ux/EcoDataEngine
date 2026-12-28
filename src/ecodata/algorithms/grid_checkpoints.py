"""Optional local restart cache for the audited, time-separable grid executor.

Only use a private scratch directory. Hashes detect stale or damaged data, not
a malicious writer with access to that directory. A cache is never a receipt.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import netCDF4
import numpy as np
import xarray as xr


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _hash(path):
    h = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def _implementation():
    # Restrict restart to source installations. Do not silently reuse a cache
    # between versions of the registered executor, routing or numeric stack.
    root = Path(__file__).resolve().parents[1]
    code = sorted(root.rglob("*.py"))
    if not code or not (root / "algorithms/streaming_deployment.py").is_file():
        raise ValueError("Grid checkpoints require a source installation")
    import pandas as pd
    return dict(platform=sys.platform, python=sys.version, byteorder=sys.byteorder,
                numpy=np.__version__, netcdf=netCDF4.__version__, xarray=xr.__version__,
                pandas=pd.__version__, code={p.relative_to(root).as_posix(): _hash(p) for p in code})


class VerifiedSlabs:
    def __init__(self, directory, paths, variable, graph, frames, constraints):
        self.inputs = tuple(Path(p) for p in paths)
        self.digests = [_hash(p) for p in self.inputs]
        task = dict(format=1, inputs=self.digests, variable=variable, graph=graph,
                    block_frames=frames, constraints=constraints or {}, runtime=_implementation())
        self.key = sha256(_json(task)).hexdigest()
        self.directory = Path(directory) / self.key
        self.directory.mkdir(parents=True, exist_ok=True)
        self.restored = self.corrupt = 0
        self.used = []

    def load(self, left, shape, dtype):
        path = self.directory / f"{left}.slab"
        self.used.append(path)
        try:
            with path.open("rb") as f:
                expected = f.read(32)
                header = f.readline(65537)
                count = int(np.prod(shape))
                if len(header) > 65536 or os.fstat(f.fileno()).st_size != (
                        32 + len(header) + count * np.dtype(dtype).itemsize):
                    raise ValueError("Incomplete block")
                values = np.fromfile(f, dtype=dtype, count=count).reshape(shape)
                h = sha256(header)
                h.update(memoryview(values).cast("B"))
                if h.digest() != expected:
                    raise ValueError("Invalid checkpoint digest")
                detail = json.loads(header)
                if (detail["task"], detail["left"]) != (self.key, left):
                    raise ValueError("Unexpected checkpoint position")
                counts = detail["counts"]
                if not isinstance(counts, dict) or any(type(v) is not int or v < 0 for v in counts.values()):
                    raise ValueError("Invalid counts")
                if counts and sum(counts.values()) != count:
                    raise ValueError("Invalid checkpoint coverage")
        except FileNotFoundError:
            return None
        except (ValueError, KeyError, TypeError):
            self.corrupt += 1
            return None
        self.restored += 1
        return values, counts

    def save(self, left, values, counts):
        header = _json(dict(task=self.key, left=left, counts=counts)) + b"\n"
        if len(header) > 65536:
            raise ValueError("Checkpoint routing metadata too large")
        data = memoryview(np.ascontiguousarray(values)).cast("B")
        h = sha256(header)
        h.update(data)
        tmp = NamedTemporaryFile(dir=self.directory, delete=False, suffix=".tmp")
        try:
            with tmp:
                tmp.write(h.digest())
                tmp.write(header)
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, self.directory / f"{left}.slab")
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def finish(self):
        if self.digests != [_hash(p) for p in self.inputs]:
            raise ValueError("Input changed during frozen deployment")
        return dict(task_sha256=self.key, input_sha256=self.digests, reused=self.restored,
                    recomputed=len(self.used) - self.restored, damaged=self.corrupt)

    def discard(self):
        # Publication already succeeded. Cleanup failures must not invalidate it.
        for path in self.used:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            self.directory.rmdir()
        except OSError:
            pass
