"""Find the centre line of a scroll, the umbilicus, that nobody has drawn yet.

The centre is where the most windings lie around (see around.py). This is read
off on a few dozen thin sections all along the scroll. Then a line is laid
through them that has as many windings around it as it can have without leaps:
in a flattened scroll all places in the innermost gap are about as good, and
where a section is crushed those above and below know better.
"""

from __future__ import annotations

import datetime
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import binary_dilation, binary_erosion, label, zoom

from . import bucket
from .around import slopes, windings_around
from .faces import CELL, COVERED, PIXEL, sums_of
from .frame import Frame
from .volume import Volume

#: Sections along the scroll, and planes that are summed in each.
SECTIONS, PLANES = 72, 4
#: Sides of the squares of cells between which the line may choose.
WIDE = 2
#: What it costs the line, in windings, to go d pixels aside on the way up by h
#: is STIFF * d * d / h.
STIFF = 0.006
#: The line keeps to the middle of all places next to each other through which
#: a line leads that is worse by less than so many windings.
WITHIN = 8.0
#: A section holds a scroll, and not only what it is packed in, if it covers at
#: least this share of the area that is usual, with this share of the windings,
#: and if the way that its sheets face is on average known this well.
AREA, HIGH, SURE = 0.15, 0.25, 0.3
#: This is far from the best place of a section, in windings.
FAR = 60.0
#: Windings that must lie between the centre and the rim for that side of the
#: scroll to count as there, and the number of sides that are looked at.
LEAST, SIDES = 3, 72
#: Nearer to the line than so many cells it is not asked which way sheets face.
NEAR = 6
#: In the picture: sections in a row and in all, about how many pixels one is
#: wide, and windings from one ring to the next.
ACROSS, SHOWN, WIDTH, RINGS = 4, 12, 600, 10


@dataclass
class Section:
    """A section across the scroll: its height in pixels, how many windings
    lie around each cell (nan outside of the scroll), and which way the
    sheets face: the angle of their outer face, and how sure it is."""

    height: float
    around: np.ndarray
    angle: np.ndarray
    sure: np.ndarray

    def windings(self) -> float:
        """From the middle of the scroll to its rim, for half of the rim."""
        inside = ~np.isnan(self.around)
        rim = inside & binary_dilation(~inside, iterations=3)
        return float(np.nanmax(self.around) - np.median(self.around[rim]))

    def away(self, place) -> float:
        """Share of the sheets that face away from a place (yx, in pixels),
        where it is known which way they face: nearly all of them if they go
        round it, and a half by chance."""
        y, x = (np.arange(n) - ((at + 0.5) / CELL - 0.5)
                for n, at in zip(self.around.shape, place))
        out = np.cos(self.angle - np.arctan2(y[:, None], x)) > 0
        known = np.where(np.isnan(self.around)
                         | (np.hypot(y[:, None], x) < NEAR), 0, self.sure)
        return float((known * out).sum() / max(known.sum(), 1e-6))

    def sides(self, place) -> float:
        """Share of the sides on which windings lie between a place (yx, in
        pixels) and the rim: 1 in a whole scroll, about a half where the
        scroll is broken through the middle or the centre is missing."""
        turn = np.arange(SIDES)[:, None] * 2 * np.pi / SIDES
        way = np.arange(0, 2 * max(self.around.shape), 0.5)
        y, x = (np.rint((at + 0.5) / CELL - 0.5 + step * way).astype(int)
                for at, step in zip(place, (np.sin(turn), np.cos(turn))))
        within = (y >= 0) & (x >= 0) & (y < self.around.shape[0]) \
            & (x < self.around.shape[1])
        met = np.where(within, self.around[y * within, x * within], np.nan)
        low = np.where(np.isnan(met), np.inf, met).min(1)
        return float((np.nanmax(self.around) - low >= LEAST).mean())


def summed(surfaces, scan, count, planes, pool):
    """Heights, and sums over the cells, of thin sections of a scroll, one
    after the other. The planes of one lie in the same chunks, so that little
    is read."""
    shape = np.minimum(surfaces.shape, scan.shape)
    depth = scan.chunks[0]
    layers = np.linspace(0, max(shape[0] // depth, 1) - 1, count)
    step = max(depth // planes, 1)
    for layer in np.unique(layers.round().astype(int)):
        low = int(layer * depth + depth / planes / 2)
        box = ((low, 0, 0), (min(low + step * (planes - 1) + 1, shape[0]),
                             *shape[1:]), (step, 1, 1))
        sheets, grey = surfaces.read(*box) > 0, scan.read(*box)
        if (sheets & (grey > 0)).mean() > 0.001:
            yield (low + step * (len(grey) - 1) / 2,
                   sum(pool.map(sums_of, sheets, grey)))


def solved(near, k, planes) -> Section:
    """The one numbered ``k`` of (height, sums) that lie next to each other."""
    height, sums = near[k]
    known = slopes([s for _, s in near], k, planes)
    around, faces = windings_around(known)
    inside = sums[COVERED] > 0.9 * planes * CELL * CELL
    around[~binary_erosion(inside, iterations=2)] = np.nan
    sign = np.sign(faces)
    return Section(height, around,
                   np.arctan2(sign * known.up, sign * known.right),
                   known.known * abs(faces))


def with_scroll(found) -> list[Section]:
    """Those of the sections that hold a scroll."""
    seen = []
    for one in found:
        inside = ~np.isnan(one.around)
        if inside.any() and one.sure[inside].mean() > SURE:
            seen.append((one, inside.sum(), np.ptp(one.around[inside])))
    if not seen:
        raise LookupError("no scroll is seen in these volumes")
    area, high = np.median([usual for _, *usual in seen], 0)
    return [one for one, a, h in seen if a > AREA * area and h > HIGH * high]


def sections(surfaces, scan, count=SECTIONS, planes=PLANES,
             workers=None) -> list[Section]:
    """Read and solve sections all along the scroll."""
    waiting, near = [], []
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        for one in summed(surfaces, scan, count, planes, pool):
            near = [*near[-2:], one]
            if len(near) > 1:
                waiting.append(pool.submit(solved, near, len(near) - 2,
                                           planes))
        if near:
            waiting.append(pool.submit(solved, near, len(near) - 1, planes))
        found = [job.result() for job in waiting]
    return with_scroll(found)


@njit(cache=True, nogil=True)
def _spread(value, cost):
    """For every place, the best value that may be reached from it, less
    ``cost`` times the square of the way there."""
    for _ in range(2):                       # down the columns, then the rows
        out = np.full(value.shape, -np.inf)
        for i in range(len(value)):
            for k in range(len(value)):
                less = cost * (i - k) ** 2
                if less < 2 * FAR:
                    for j in range(value.shape[1]):
                        out[i, j] = max(out[i, j], value[k, j] - less)
        value = out.T.copy()
    return value


def line_through(heights, maps, stiff=STIFF, within=WITHIN) -> np.ndarray:
    """(n, 2) yx in pixels, from how many windings lie around each cell."""
    size = WIDE * CELL
    worth, outside = [], []
    for value in maps:
        value = np.pad(value, [(0, -n % WIDE) for n in value.shape],
                       constant_values=np.nan)
        value = np.where(np.isnan(value), -1e9, value.astype(float)).reshape(
            value.shape[0] // WIDE, WIDE, -1, WIDE).max((1, 3))
        outside.append(value < -1e8)
        worth.append(np.maximum(value - value.max(), -FAR))
    cost = stiff * size ** 2 / np.diff(heights)
    up, down = [worth[0]], [np.zeros_like(worth[0])]
    for value, less in zip(worth[1:], cost):
        up.append(value + _spread(up[-1], less))
    for value, less in zip(worth[:0:-1], cost[::-1]):
        down.insert(0, _spread(value + down[0], less))
    line = []
    for one, two, lost in zip(up, down, outside):
        # The best line through each place, and all that are nearly as good.
        whole = one + two
        weight = np.maximum(1 + (whole - whole.max()) / within, 0)
        joined, _ = label(weight > 0, np.ones((3, 3)))
        weight[joined != joined.flat[whole.argmax()]] = 0
        # Where the scroll is broken off those opposite count twice: else the
        # middle would lie too far in.
        best = np.unravel_index(whole.argmax(), whole.shape)
        opposite = [2 * b - np.arange(n) for b, n in zip(best, whole.shape)]
        there = [(k >= 0) & (k < len(k)) for k in opposite]
        weight += lost * np.outer(*there) \
            * weight[np.ix_(*(k * t for k, t in zip(opposite, there)))]
        line.append([((np.arange(n) + 0.5) * size - 0.5)
                     @ weight.sum(1 - axis) / weight.sum()
                     for axis, n in enumerate(weight.shape)])
    return np.array(line)


@dataclass
class Centre:
    """A centre line that was found, (n, 3) zyx in pixels of the volumes it
    was found in, and the sections that it was found on."""

    line: np.ndarray
    sections: list[Section]

    def document(self, frame, **about) -> dict:
        """The line in the format of the published ones, in the voxels that
        ``frame`` leads to. The score of a point says how many of 100 sheets
        around it face away from it."""
        points = np.rint(frame.points(self.line)).astype(int).tolist()
        scores = [round(100 * section.away(place)) for section, place
                  in zip(self.sections, self.line[:, 1:])]
        now = datetime.datetime.now(datetime.timezone.utc)
        return {
            "control_points": [{"x": x, "y": y, "z": z, "score": score}
                               for (z, y, x), score in zip(points, scores)],
            "metadata": {
                "annotator": "found by sheetrays centre, no manual points",
                "total_points": len(points),
                "timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ"), **about}}


def picture(sections, line) -> np.ndarray:
    """Sections from the lower heights to the upper, in rows, as (rows,
    columns, 3) colours: the colour says where the outer face of the sheets
    looks, and it is dark where that is not known. In a scroll that is well
    understood the colours go once round the centre, which is marked. Rings are
    ten windings apart."""
    shown = np.linspace(0, len(sections) - 1, min(SHOWN, len(sections)))
    shown = np.unique(shown.round().astype(int))
    inside = np.any([~np.isnan(s.around) for s in sections], axis=0)
    box = [slice(max(where.min() - 4, 0), where.max() + 5)
           for where in np.nonzero(inside)]
    dots = max(WIDTH // max(b.stop - b.start for b in box), 1)
    panels = []
    for k in shown:
        part = sections[k]
        around = part.around[tuple(box)]
        turn = np.repeat(np.repeat(part.angle[tuple(box)], dots, 0), dots, 1)
        light = zoom(part.sure[tuple(box)], dots, order=1, grid_mode=True,
                     mode="nearest")
        phase = turn[..., None] + 2 * np.pi / 3 * np.array([0, -1, 1])
        colour = light[..., None] * (0.55 + 0.45 * np.cos(phase))
        depth = zoom(np.nanmax(around) - np.nan_to_num(around, nan=1e6), dots,
                     order=1, grid_mode=True, mode="nearest")
        ring = np.floor(depth / RINGS)
        edge = (ring != np.roll(ring, 1, 0)) | (ring != np.roll(ring, 1, 1))
        colour[edge & (depth < 1e3)] = 0.85
        y, x = np.ogrid[:depth.shape[0], :depth.shape[1]]
        away = np.hypot(*(
            v - ((at + 0.5) / CELL - b.start) * dots + 0.5
            for v, at, b in zip((y, x), line[k, 1:], box)))
        colour[away < 9] = 0
        colour[(away < 8) & (away > 5) | (away < 2)] = 1
        panels.append(np.pad(colour, ((0, 6), (0, 6), (0, 0))))
    while len(panels) % ACROSS:
        panels.append(np.zeros_like(panels[0]))
    rows = [np.concatenate(panels[k:k + ACROSS], 1)
            for k in range(0, len(panels), ACROSS)]
    return (np.concatenate(rows) * 255).round().astype(np.uint8)


def png(colours) -> bytes:
    """A picture of (rows, columns, 3) bytes as a file."""

    def part(name, data):
        return struct.pack(">I", len(data)) + name + data \
            + struct.pack(">I", zlib.crc32(name + data))

    height, width, _ = colours.shape
    rows = np.pad(colours.reshape(height, -1), ((0, 0), (1, 0)))
    return b"\x89PNG\r\n\x1a\n" \
        + part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))\
        + part(b"IDAT", zlib.compress(rows.tobytes(), 9)) + part(b"IEND", b"")


def find(surfaces, scan, count=SECTIONS, workers=None) -> Centre:
    """The centre line of the scroll in two volumes of the same voxels, about
    19 micrometres wide."""
    found = sections(surfaces, scan, count, workers=workers)
    heights = [s.height for s in found]
    line = line_through(heights, [s.around for s in found])
    return Centre(np.c_[heights, line], found)


def of(scroll, count=SECTIONS, workers=None, scan=None) -> tuple:
    """The centre line of a published scroll, and the document that says where
    it lies, in the voxels of the scan as those that are published do. The
    scan is the newest that surfaces were predicted on, if none is named."""
    surfaces, scan, level, known = bucket.coarse(scroll, PIXEL, scan)
    found = find(Volume(surfaces, threads=48), Volume(scan, threads=48), count,
                 workers)
    slices, height, width = Volume(f"{known['volume']}0").shape
    return found, found.document(
        Frame.scaled(2 ** level),
        volume=known["volume"].rstrip("/").rsplit("/", 1)[1],
        volume_width=width, volume_height=height, volume_slices=slices,
        voxelsize_um=known["voxel_size_um"])
