"""The winding of any place on a sheet, by the numbered strands of a kit.

The strands of a kit lie in planes some fifty voxels apart. So the plane
through a place is thinned as well, in a window round the place, and the
strand that is found there takes the number of the strands along the scroll
which it crosses.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from sheetrays import numbering
from sheetrays.strands import thinned
from sheetrays.volume import Volume

#: Half the width of the window, and how far a place may be from its strand.
HALF, NEAR = 112, 6.0


class Window:
    """Windows of single planes of a volume, all of them known beforehand."""

    def __init__(self, path, places, half=HALF, most=40):
        self.volume, self.half, self.most = Volume(path), half, most
        self.unpacked = OrderedDict()
        # All chunks are fetched at once, and unpacked when they are needed.
        # Here none is kept unpacked: together they are gigabytes.
        self.volume.kept = {}
        size = np.array(self.volume.chunks)
        corners = [np.rint(places) + (0, a, b)
                   for a in (-half, half - 1) for b in (-half, half - 1)]
        needed = np.unique(np.concatenate(corners).astype(int) // size, axis=0)
        for _ in self.volume.pool.map(self.volume.chunk, map(tuple, needed)):
            pass

    def _unpacked(self, index):
        if index not in self.unpacked:
            chunk = self.volume.chunk(index)
            self.unpacked[index] = np.zeros(self.volume.chunks, bool) \
                if chunk is None else chunk > 127
            if len(self.unpacked) > self.most:
                self.unpacked.popitem(last=False)
        self.unpacked.move_to_end(index)
        return self.unpacked[index]

    def __call__(self, place):
        """The corner of the window round a place, and what is in it."""
        z, *low = (np.rint(place).astype(int)
                   - (0, self.half, self.half)).tolist()
        depth, *wide = self.volume.chunks
        out = np.zeros((2 * self.half, 2 * self.half), bool)
        first = [v // n for v, n in zip(low, wide)]
        last = [(v + 2 * self.half - 1) // n for v, n in zip(low, wide)]
        for j in range(first[0], last[0] + 1):
            for i in range(first[1], last[1] + 1):
                chunk = self._unpacked((z // depth, j, i))[z % depth]
                a, b = j * wide[0] - low[0], i * wide[1] - low[1]
                target = out[max(a, 0):a + wide[0], max(b, 0):b + wide[1]]
                target[:] = chunk[max(-a, 0):, max(-b, 0):][
                    :target.shape[0], :target.shape[1]]
        return np.array(low), out


def _in_layer(job):
    folder, surfaces, n, places = job
    kept = numbering.Kept(Path(folder))
    layer = kept.layer(n)[0]
    window = Window(surfaces, places)
    points = layer.strands.points
    along = layer.along[np.argsort(points[layer.along, 0], kind="stable")]
    heights = points[along, 0]
    turn = numbering.turns(places, kept.centre)
    out = [np.empty((4, 0))]
    for k in np.lexsort((places[:, 2] // 192, places[:, 1] // 192)):
        z = int(np.rint(places[k, 0]))
        low, sheets = window(places[k])
        pixels, length = thinned(sheets)
        if len(pixels) == 0:
            continue
        off = np.hypot(*(pixels + low - places[k, 1:]).T)
        here = off.argmin()
        if off[here] > NEAR:
            continue
        strand = np.repeat(np.arange(len(length)), length)
        mine = np.flatnonzero(strand == strand[here])
        cross = along[slice(*np.searchsorted(heights, (z, z + 1)))]
        cross = cross[(abs(points[cross, 1:] - low - HALF) < HALF).all(1)]
        if len(cross) == 0:
            continue
        away = np.hypot(*(points[cross, None, 1:] - low
                          - pixels[mine]).transpose(2, 0, 1))
        met = away.min(1) <= numbering.MEET
        out.append(np.stack([
            np.full(met.sum(), k), kept.first[n] + layer.piece[cross[met]],
            kept.sense * np.rint(turn[k] - layer.turn[cross[met]]),
            abs(mine[away[met].argmin(1)] - here)]))
    return n, np.concatenate(out, 1)


def crossings(folder, surfaces, places, workers=2):
    """What the strands at some places (n, 3), zyx in voxels of the surfaces,
    cross: index of the place, piece of a strand along the scroll, what has
    to be added to its number, and how far off that is. One row each."""
    kept = numbering.Kept(Path(folder))
    places = np.asarray(places, float)
    n = np.searchsorted(kept.begin, np.rint(places[:, 0]), "right") - 1
    n[(n >= 0) & (np.rint(places[:, 0]) >= kept.begin[n] + kept.depth)] = -1
    jobs = [(str(folder), surfaces, k, places[n == k])
            for k in np.unique(n[n >= 0])]
    out = [np.empty((4, 0))]
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        for k, found in pool.map(_in_layer, jobs):
            found[0] = np.flatnonzero(n == k)[found[0].astype(int)]
            out.append(found)
    return np.concatenate(out, 1)


def numbers_of(crossed, number, count):
    """The winding of each of ``count`` places, as seen from the umbilicus at
    the angle of the place, from their :func:`crossings`; nan where no strand
    is. It is what most crossings say, and of these the nearest count most."""
    place, piece = crossed[:2].astype(int)
    value = (number[piece] + crossed[2]).astype(int)
    low = value.min(initial=0)
    said, which = np.unique(place * 4096 + value - low, return_inverse=True)
    weight = np.bincount(which, 1 / (20.0 + crossed[3]))
    order = np.argsort(weight)
    out = np.full(count, np.nan)
    out[said[order] // 4096] = said[order] % 4096 + low
    return out


def numbers_at(folder, surfaces, places, workers=2):
    """:func:`numbers_of` places by the numbers of a kit. What they cross is
    kept beside these, for when the pieces are numbered anew."""
    kept = numbering.Kept(Path(folder))
    file = Path(folder) / "crossings.npz"
    same = False
    if file.is_file():
        with np.load(file) as f:
            same = (np.array_equal(f["places"], places)
                    and np.array_equal(f["first"], kept.first))
            crossed = f["crossed"]
    if not same:
        crossed = crossings(folder, surfaces, places, workers)
        np.savez(file, places=places, first=kept.first, crossed=crossed)
    return numbers_of(crossed, kept.number, len(places))
