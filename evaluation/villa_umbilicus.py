"""Centre lines as villa's vc_gen_umbilicus finds them, to compare with.

    python villa_umbilicus.py SCROLL[:SCAN]... [--slices N]

It follows normalgridtools.cpp and vc_gen_umbilicus.cpp of villa's
volume-cartographer (71b92c0c) step by step: on a slice of the
published normal grids it looks for the place that the normals of the sheets
point at best, among 1,000 at random and then uphill. ``uncrush`` first
stretches a flattened section back towards round, and ``zfit`` lays one smooth
curve through the slices. Only the random numbers are drawn by another
generator. Writes evaluation/cache/villa_umbilici/SCROLL.json: for every slice
the median of nine repeats, in the voxels of the scan, plain and with
--uncrush 1.5, and both after --zfit over twice the way from slice to slice.
"""

import argparse
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from sheetrays import bucket
from sheetrays.web import load

CACHE = Path(__file__).parent / "cache" / "villa_umbilici"
SAMPLES, CANDIDATES, REPEATS, UNCRUSH = 10000, 1000, 9, 1.5


def segments_of(file):
    """(n, 2, 2) ends of the pieces of sheets in a slice, xy, and the size of
    the slice (width, height)."""
    data = load(file)
    if len(data) < 52:                       # nothing in this slice
        return np.zeros((0, 2, 2)), (0, 0)
    assert data[:4] == b"VCGS"
    head = struct.unpack(">13I", data[:52])
    size, count, at = head[4:6], head[8], head[10]
    pieces = []
    for _ in range(count):
        *first, length = struct.unpack(">3I", data[at:at + 12])
        steps = np.frombuffer(data[at + 12:at + 12 + length], np.int8)
        at += 12 + length
        path = np.cumsum(np.r_[[first], steps.reshape(-1, 2)], 0)
        pieces.append(np.stack([path[:-1], path[1:]], 1))
    return (np.concatenate(pieces) if pieces
            else np.zeros((0, 2, 2))).astype(float), size


def stretch(segments, beta):
    """The matrix that makes a crushed section round again, and the middle of
    the section, or None if it is to be left as it is."""
    middle = segments.mean(1)
    low = middle.min(0)
    cell = max(1.0, (middle.max(0) - low).max() / 32)
    column, row = np.minimum(32, ((middle - low) / cell).astype(int)).T
    cells = row * 33 + column
    way = segments[:, 1] - segments[:, 0]
    length = np.hypot(*way.T)
    good = length > 0
    nx, ny = -way[good, 1] / length[good], way[good, 0] / length[good]
    weight = 1 / np.bincount(cells)[cells][good]
    xx, xy, yy = ((weight * v).sum() for v in (nx * nx, nx * ny, ny * ny))
    turn = np.arctan2(ny, nx)
    turn = np.where(turn < 0, turn + np.pi, turn)
    bins = np.bincount(np.minimum(11, (turn / (np.pi / 12)).astype(int)),
                       weight, 12)
    half, r = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy)
    if bins.min() * 12 < 0.01 * bins.sum() or half - r <= 0 \
            or half + r < 1.1 * (half - r):
        return None
    t = 0.5 * np.arctan2(2 * xy, xx - yy)
    f, g = (((half + s * r) / half) ** (beta / 2) for s in (1, -1))
    return np.array([[f * np.cos(t), f * np.sin(t)],
                     [-g * np.sin(t), g * np.cos(t)]]), middle.mean(0)


@njit(cache=True, nogil=True)
def _score(px, py, nx, ny, x, y, near):
    total = 0.0
    for j in range(len(px)):
        dx, dy = px[j] - x, py[j] - y
        far = np.sqrt(dx * dx + dy * dy)
        if far < 1e-6:
            continue
        cosine = (dx * nx[j] + dy * ny[j]) / far
        total += cosine * cosine / (max(100.0, far) if near else 1.0)
    return total


@njit(cache=True, nogil=True)
def _climbed(px, py, nx, ny, tries):
    best, x, y = -1.0, 0.0, 0.0
    for k in range(len(tries)):
        score = _score(px, py, nx, ny, tries[k, 0], tries[k, 1], False)
        if score > best:
            best, x, y = score, tries[k, 0], tries[k, 1]
    best, step = _score(px, py, nx, ny, x, y, True), 1024.0
    while step >= 1:
        moved = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                score = _score(px, py, nx, ny, x + dx * step, y + dy * step,
                               True)
                if score > best:
                    best, x, y, moved = score, x + dx * step, y + dy * step, \
                        True
        if not moved:
            step /= 2
    return x, y


def estimated(segments, size, beta, seed):
    """The place (x, y) that the sheets of one slice point at."""
    rng = np.random.default_rng(seed)
    drawn = segments[rng.integers(0, len(segments), SAMPLES)]
    point = drawn.mean(1)
    way = drawn[:, 1] - drawn[:, 0]
    way /= np.maximum(np.hypot(*way.T), 1e-12)[:, None]
    normal = np.stack([-way[:, 1], way[:, 0]], 1)
    low, high = np.zeros(2), np.array(size, float)
    more = stretch(segments, beta) if beta else None
    if more:
        matrix, centre = more
        point = (point - centre) @ matrix.T
        normal = normal @ np.linalg.inv(matrix)
        normal /= np.hypot(*normal.T)[:, None]
        ends = (segments.mean(1) - centre) @ matrix.T
        low, high = ends.min(0), ends.max(0)
    place = np.array(_climbed(*point.T.copy(), *normal.T.copy(),
                              rng.uniform(low, high, (CANDIDATES, 2))))
    return np.linalg.solve(matrix, place) + centre if more else place


def smoothed(z, xy, width):
    """--zfit: a robust straight line round every slice (Cleveland 1979)."""

    def lines(weight):
        near = np.clip(1 - abs(np.subtract.outer(z, z) / width) ** 3, 0,
                       None) ** 3 * weight
        out = xy.copy()
        for k, w in enumerate(near):
            if (w > 0).sum() >= 3:
                middle, about = w @ z / w.sum(), w @ xy / w.sum()
                slope = (w * (z - middle)) @ (xy - about) \
                    / (w @ (z - middle) ** 2)
                out[k] = about + slope * (z[k] - middle)
        return out

    weight = np.ones(len(z))
    for _ in range(3):
        off = np.hypot(*(xy - lines(weight)).T)
        weight = (1 - np.minimum(off / (6 * np.median(off)), 1) ** 2) ** 2
    return lines(weight)


def centre_lines(scroll, scan, count, pool):
    surfaces = bucket.surfaces_in(scroll, scan)
    grids = surfaces.rstrip("/").rsplit("/", 1)[0].replace(
        ".zarr", ".normal-grids") + "/xy/"
    files = bucket.listing(grids.removeprefix(bucket.OPEN_DATA), "")
    if not files:
        return None
    scale = 2 ** bucket.scan_of(surfaces)[1]
    chosen = np.linspace(0, len(files) - 1, count + 1)
    chosen = ((chosen[1:] + chosen[:-1]) / 2).round().astype(int)

    def slice_of(k):
        segments, size = segments_of(bucket.OPEN_DATA + files[k])
        if len(segments) < 500:
            return None
        return [np.median([estimated(segments, size, beta, seed)
                           for seed in range(1, REPEATS + 1)], 0)
                for beta in (0, UNCRUSH)]

    found = list(pool.map(slice_of, chosen))
    z = np.array([k for k, f in zip(chosen, found) if f], float)
    xy = np.array([f for f in found if f])
    lines = {"plain": xy[:, 0], "uncrush": xy[:, 1]}
    width = 2 * np.diff(chosen).mean()
    for name in list(lines):
        lines[name + "_zfit"] = smoothed(z, lines[name], width)
    return {name: ((np.c_[z, line[:, ::-1]] + 0.5) * scale - 0.5).round(1)
            .tolist() for name, line in lines.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scrolls", nargs="+")
    parser.add_argument("--slices", type=int, default=72)
    a = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for name in a.scrolls:
            scroll, _, scan = name.partition(":")
            lines = centre_lines(scroll, scan or None, a.slices, pool)
            if not lines:
                print(scroll, "has no published normal grids", flush=True)
                continue
            (CACHE / f"{scroll}.json").write_text(json.dumps(lines))
            print(scroll, len(lines["plain"]), "slices", flush=True)
