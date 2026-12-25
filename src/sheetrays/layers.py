"""Cut the layers of a scan about a flat surface: the stack of pictures in
which ink detection looks for ink."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np
from numba import njit
from scipy.ndimage import map_coordinates

from .across import normals

#: Rows and columns of a tile, which is cut in one go and stored as one chunk.
TILE = 256


def outward(grid):
    """Unit vectors across a piece of a roll, away from the middle of it."""
    normal = normals(grid)
    # A strip is bent about the middle, so that its points lie further out
    # than the mean of their row.
    out = grid - np.nanmean(grid, axis=1, keepdims=True)
    return normal * np.sign(np.nansum(out * normal))


@njit(cache=True, nogil=True)
def _cut(box, place, facing, steps, out):
    """Values of a box of voxels on short lines across a surface, by linear
    interpolation; nothing is written where a line leaves the box."""
    deep, high, wide = box.shape
    for i in range(place.shape[0]):
        for j in range(place.shape[1]):
            if np.isnan(place[i, j, 0]) or np.isnan(facing[i, j, 0]):
                continue
            for k in range(len(steps)):
                z = place[i, j, 0] + steps[k] * facing[i, j, 0]
                y = place[i, j, 1] + steps[k] * facing[i, j, 1]
                x = place[i, j, 2] + steps[k] * facing[i, j, 2]
                a, b, c = int(np.floor(z)), int(np.floor(y)), int(np.floor(x))
                if a < 0 or b < 0 or c < 0 or a + 1 >= deep \
                        or b + 1 >= high or c + 1 >= wide:
                    continue
                z, y, x = z - a, y - b, x - c
                value = 0.0
                for p, q in ((a, 1 - z), (a + 1, z)):
                    value += q * (
                        (box[p, b, c] * (1 - x) + box[p, b, c + 1] * x)
                        * (1 - y)
                        + (box[p, b + 1, c] * (1 - x)
                           + box[p, b + 1, c + 1] * x) * y)
                out[k, i, j] = value


def cut(volume, grid, folder, *, across, depth):
    """Write a zarr v2 array (layer, row, column) with the values of
    ``volume`` on a surface and ``depth`` voxels to both sides of it, all one
    voxel apart, and return its shape. The layers run inward, as they do in
    the published ones, on which ink detection was trained: the last one is
    nearest to the middle of the roll, which the written side faces.

    ``grid`` holds zyx places in voxels of the volume, rows and columns
    ``across`` voxels apart.
    """
    steps = np.arange(depth, -depth - 1.0, -1)
    size = [int((n - 1) * across) + 1 for n in grid.shape[:2]]
    facing = outward(grid)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    codec = numcodecs.Blosc("zstd", clevel=3)
    kind = np.dtype(volume.dtype).newbyteorder("<")
    (folder / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": [len(steps), *size],
        "chunks": [len(steps), TILE, TILE], "dtype": kind.str,
        "compressor": codec.get_config(), "fill_value": 0, "order": "C",
        "filters": None, "dimension_separator": "."}))

    def tile(corner):
        at = np.mgrid[tuple(slice(i, min(i + TILE, n))
                            for i, n in zip(corner, size))] / across
        # Only the part of the surface that is needed.
        low = at.min((1, 2)).astype(int)
        part = tuple(slice(a, int(b) + 2)
                     for a, b in zip(low, at.max((1, 2))))
        at -= low[:, None, None]
        place, across_it = (np.stack([map_coordinates(
            g[part][..., k], at, order=1, cval=np.nan) for k in range(3)], -1)
            for g in (grid, facing))
        if np.isnan(place[..., 0]).all():
            return
        first = np.floor(np.nanmin(place, (0, 1))).astype(int) - depth - 1
        last = np.ceil(np.nanmax(place, (0, 1))).astype(int) + depth + 2
        out = np.zeros((len(steps), TILE, TILE), np.float32)
        _cut(volume.read(first, last), place - first, across_it, steps, out)
        if out.any():
            if kind.kind in "iu":
                out = np.rint(out)
            name = ".".join(str(i // TILE) for i in corner)
            (folder / f"0.{name}").write_bytes(
                codec.encode(out.astype(kind)))

    volume.kept = {}
    with ThreadPoolExecutor(4) as pool:
        for row in range(0, size[0], TILE):
            list(pool.map(tile, ((row, column)
                                 for column in range(0, size[1], TILE))))
            # Of what these tiles used the next ones need what lies about
            # their common edge.
            edge = grid[min(int((row + TILE) / across), len(grid) - 1), :, 0]
            needed = set(np.unique(edge[np.isfinite(edge)]
                                   // volume.chunks[0]).astype(int))
            volume.kept = {k: v for k, v in volume.kept.items()
                           if k[0] in needed}
    volume.kept = None
    return len(steps), *size
