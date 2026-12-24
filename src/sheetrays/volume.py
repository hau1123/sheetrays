"""Read boxes from chunked volumes (zarr v2), on disk or over https."""

from __future__ import annotations

import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np

from .web import fetch


class Volume:
    """One 3D array of a zarr v2 store. ``read`` returns a box in zyx order."""

    def __init__(self, path: str, *, threads: int = 24, tries: int = 6,
                 keep: bool = False):
        self.path = str(path).rstrip("/") + "/"
        self.remote = "://" in self.path
        self.tries = tries
        #: Compressed chunks read so far, when ``keep`` is set.
        self.kept = {} if keep else None
        meta = self._get(".zarray")
        if meta is None:
            # An OME-Zarr group: its full-resolution level is array "0".
            self.path += "0/"
            meta = self._get(".zarray")
        if meta is None:
            raise FileNotFoundError(f"no zarr v2 array at {path}")
        meta = json.loads(meta)
        self.shape = tuple(meta["shape"])
        self.chunks = tuple(meta["chunks"])
        self.dtype = np.dtype(meta["dtype"])
        self.fill = meta.get("fill_value") or 0
        self._separator = meta.get("dimension_separator", ".")
        self._codec = (numcodecs.get_codec(meta["compressor"])
                       if meta.get("compressor") else None)
        if len(self.shape) != 3 or meta.get("filters"):
            raise ValueError(f"unsupported array layout at {self.path}")
        self.pool = ThreadPoolExecutor(threads)

    def _get(self, key: str) -> bytes | None:
        """Contents of one object, or None when it does not exist."""
        if not self.remote:
            file = Path(self.path) / key
            return file.read_bytes() if file.is_file() else None
        return fetch(self.path + urllib.parse.quote(key), self.tries)

    def chunk(self, index: tuple[int, int, int]) -> np.ndarray | None:
        """One chunk, or None where nothing is written."""
        key = self._separator.join(map(str, index))
        if self.kept is None:
            raw = self._get(key)
        else:
            if index not in self.kept:
                self.kept[index] = self._get(key)
            raw = self.kept[index]
        if raw is None:
            return None
        if self._codec is not None:
            raw = self._codec.decode(raw)
        return np.frombuffer(raw, self.dtype).reshape(self.chunks)

    def read(self, lo, hi, step=(1, 1, 1)) -> np.ndarray:
        """Voxels lo <= zyx < hi, or every ``step``-th of them. The box may
        reach outside the volume."""
        lo = [int(v) for v in lo]
        hi = [int(v) for v in hi]
        # np.zeros costs nothing where no chunk is written.
        out = np.zeros([-(-(b - a) // s) for a, b, s in zip(lo, hi, step)],
                       self.dtype)
        if self.fill:
            out[:] = self.fill
        ranges = [range(max(a, 0) // c, (min(b, n) - 1) // c + 1)
                  for a, b, c, n in zip(lo, hi, self.chunks, self.shape)]
        indices = [(i, j, k) for i in ranges[0] for j in ranges[1]
                   for k in ranges[2]]

        def place(index):
            source, target = [], []
            for axis, s in enumerate(step):
                start = index[axis] * self.chunks[axis]
                first = -(-(max(lo[axis], start, 0) - lo[axis]) // s)
                end = min(hi[axis], start + self.chunks[axis],
                          self.shape[axis])
                last = -(-(end - lo[axis]) // s)
                if last <= first:
                    return
                source.append(slice(lo[axis] + first * s - start,
                                    end - start, s))
                target.append(slice(first, last))
            chunk = self.chunk(index)
            if chunk is not None:
                out[tuple(target)] = chunk[tuple(source)]

        list(self.pool.map(place, indices))
        return out
