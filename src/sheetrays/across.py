"""Look into a volume across a surface, and settle a surface on the sheets.

Strands lie in planes some fifty voxels apart, and between them a strip of
windings is only drawn smoothly. The surface prediction shows the sheet
everywhere. So the strip is moved, across itself, onto the sheet that is seen
next to it: first by what a wide neighbourhood asks for and then more and more
closely, just as it was drawn to the strands.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

#: Rows and columns of a surface that are looked at together.
BLOCK = 64, 4096
#: So many voxels to both sides a surface may be moved.
REACH = 10
#: The steps in which it settles: the blur, in rows and columns, and how far
#: off a sheet may be to count, in voxels.
STEPS = (6, 7.0), (3, 5.0), (1.5, 4.0), (0.75, 3.0)
#: Rows and columns between the places where the room to the next surface is
#: measured, and how far beside a place, in voxels, that surface may be seen.
EVERY, BESIDE = 4, 7.0


def normals(grid):
    """Unit vectors across a surface, given as a grid of places."""
    normal = np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1))
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    return normal / np.maximum(length, 1e-9)


def look(volume, shape, places, along):
    """The values of a volume on short lines across a surface, for one block
    of its ``shape`` (rows, columns) at a time: the block, as two slices, and
    an array (along, row, column). ``places(block)`` gives the zyx places in a
    block, in voxels of the volume, and the unit vectors across the surface;
    ``along`` are the steps on the lines, in voxels."""
    chunk = np.array(volume.chunks)
    # What a row of blocks used, the next one may need again.
    volume.kept, used = {}, set()
    for corner in np.ndindex(*(-(-n // b) for n, b in zip(shape, BLOCK))):
        block = tuple(slice(i * b, min((i + 1) * b, n))
                      for i, b, n in zip(corner, BLOCK, shape))
        if corner[1] == 0:
            volume.kept = {k: v for k, v in volume.kept.items() if k in used}
            used = set()
        place, facing = places(block)
        value = np.zeros((len(along), *place.shape[:2]), volume.dtype)
        there = np.isfinite(place + facing).all(-1)
        if there.any():
            place = np.rint(place[there] + along[:, None, None]
                            * facing[there]).astype(np.int32).reshape(-1, 3)
            # Every chunk is unpacked once, for all places in it.
            index = place // chunk
            low = index.min(0)
            key = np.ravel_multi_index(
                (index - low).T, index.max(0) - low + 1)
            # Few bits in a key make for a quick sort.
            order = np.argsort(key.astype(np.min_scalar_type(key.max())),
                               kind="stable")
            begin = np.flatnonzero(np.diff(key[order], prepend=-1))
            ends = np.r_[begin[1:], len(order)]
            seen = np.zeros(len(place), volume.dtype)

            def fill(job):
                mine = order[job[0]:job[1]]
                box = volume.chunk(tuple(index[mine[0]].tolist()))
                if box is not None:
                    seen[mine] = box[
                        tuple((place[mine] - index[mine] * chunk).T)]

            used.update(map(tuple, index[order[begin]].tolist()))
            list(volume.pool.map(fill, zip(begin, ends)))
            value[:, there] = seen.reshape(len(along), -1)
        yield block, value
    volume.kept = None


@njit(cache=True)
def _bits(value):
    """The steps on the line across every place at which something is, as the
    bits of a number."""
    seen = np.zeros(value.shape[1:], np.int64)
    for k in range(value.shape[0]):
        for i in range(value.shape[1]):
            for j in range(value.shape[2]):
                if value[k, i, j] > 0:
                    seen[i, j] |= 1 << k
    return seen


@njit(cache=True)
def _sheet(seen, off, far, low, high):
    """How far from the surface the middle of the sheet is that lies nearest
    to where it is drawn now, or nan if that is more than ``far`` away or not
    between ``low`` and ``high``. The bits of ``seen`` tell where on its line
    across a place meets a sheet."""
    out = np.full(seen.shape, np.nan, np.float32)
    wide = 2 * REACH + 1
    for i in range(seen.shape[0]):
        for j in range(seen.shape[1]):
            least = far
            k = 0
            while k < wide:
                if not (seen[i, j] >> k) & 1:
                    k += 1
                    continue
                begin = k
                while k < wide and (seen[i, j] >> k) & 1:
                    k += 1
                middle = (begin + k - 1) / 2 - REACH
                if (low[i, j] <= middle <= high[i, j]
                        and abs(middle - off[i, j]) <= least):
                    least = abs(middle - off[i, j])
                    out[i, j] = middle
    return out


def evenly(grid, step):
    """A surface with its rows and columns about ``step`` apart."""
    size = [np.nanmedian(np.linalg.norm(np.diff(grid, axis=a), axis=-1))
            for a in (0, 1)]
    at = np.meshgrid(*(np.arange(0, n - 1 + 1e-6, step / s)
                       for n, s in zip(grid.shape, size)), indexing="ij")
    return np.stack([map_coordinates(grid[..., k], at, order=1)
                     for k in range(3)], -1)


def _room(grid, normal, others):
    """How far each place of a surface may move, against its normal and along
    it, until it is a voxel short of half way to one of the others."""
    some = grid[::EVERY, ::EVERY]
    there = np.flatnonzero(np.isfinite(some[..., 0]))
    place = some.reshape(-1, 3)[there]
    facing = normal[::EVERY, ::EVERY].reshape(-1, 3)[there]
    room = np.full((2, some[..., 0].size), REACH, np.float32)
    for other in others:
        other = other[np.isfinite(other[..., 0])]
        away, nearest = cKDTree(other).query(
            place, distance_upper_bound=2 * REACH + BESIDE)
        met = np.flatnonzero(np.isfinite(away))
        step = ((other[nearest[met]] - place[met]) * facing[met]).sum(-1)
        across = away[met] ** 2 - step ** 2 < BESIDE ** 2
        met, step = met[across], step[across]
        at = (step > 0).astype(int), there[met]
        room[at] = np.minimum(room[at], np.maximum(abs(step) / 2 - 1, 0))
    room = room.reshape(2, *some.shape[:2]).repeat(EVERY, 1).repeat(EVERY, 2)
    low, high = room[:, :grid.shape[0], :grid.shape[1]].copy()
    return -low, high


def settled(volume, grid, others=()):
    """A surface moved onto the sheets next to it that a volume of surfaces
    shows, where it lies on one then, and where it did before. The surface is
    a grid (row, column, zyx) in voxels of the volume, nan where it has a
    hole. No place moves as far as half way to one of the ``others``, so no
    two of them end on the same sheet."""
    normal = np.nan_to_num(normals(grid)).astype(np.float32)
    seen = np.zeros(grid.shape[:2], np.int64)
    for block, value in look(volume, seen.shape,
                             lambda block: (grid[block], normal[block]),
                             np.arange(-REACH, REACH + 1)):
        seen[block] = _bits(value)
    off = np.zeros(seen.shape, np.float32)
    free, room = _room(grid, normal, ()), _room(grid, normal, others)
    before = np.isfinite(_sheet(seen, off, 1.5, *free))
    for blur, far in STEPS:
        sheet = _sheet(seen, off, far, *room)
        known = np.isfinite(sheet)
        amount = gaussian_filter(known.astype(np.float32), blur,
                                 mode="nearest")
        off += gaussian_filter(np.where(known, sheet - off, 0), blur,
                               mode="nearest") / (amount + 1e-3)
        off = np.clip(off, *room)
    return (grid + off[..., None] * normal,
            np.isfinite(_sheet(seen, off, 1.5, *free)), before)
