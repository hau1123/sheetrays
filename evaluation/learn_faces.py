"""Learn from the scan which face of a sheet is the inner one.

    python learn_faces.py [SCROLL...] --out results/faces.json

Where the centre line of a scroll is known, it is known which way is out. Here
the scan is read along lines across the sheets, from 14 pixels inside of the
surfaces to 14 pixels outside. What counts is by how much it is brighter
outside than as far inside. The weights are those that tell the two ways round
apart best on the scrolls that are learnt from. They are made blind to an even
slope of the scan, because it grows brighter towards the rim of a scroll for
other reasons. ``sheetrays.faces.WEIGHTS`` was learnt like this once, from
whole planes of the same scrolls, and is rounded; what is learnt here, from
squares that lie anywhere in them, should come out nearly the same. Then the
weights that are in use are tried on all scrolls, one place at a time.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from sheetrays import bucket, faces
from sheetrays.frame import Frame, Umbilicus
from sheetrays.volume import Volume

LEARN = "PHerc0139", "PHerc0332", "PHercParis4"
OTHERS = ("PHerc0125", "PHerc0211", "PHerc0358", "PHerc0800", "PHerc0813",
          "PHerc0826", "PHerc1203", "PHerc1451", "PHercMANB")
REACH = len(faces.WEIGHTS)
#: Heights of a scroll, squares that are read at each of them, their side in
#: pixels and what is left out along it, and one in so many pixels of sheets
#: that is looked at.
HEIGHTS, SQUARES, SIDE, EDGE, EVERY = 24, 12, 256, REACH + 2, 5
#: The scans are published at levels up to this one.
COARSEST = 5
#: Sheets that run more straight to the centre than this say little about it.
ACROSS = 0.8


def centre_line(scroll, scan):
    """The published line, in the voxels of the scan."""
    file = bucket.umbilici_of(scroll)[-1]
    number, way = bucket.number(file), Frame.scaled(1)
    if number != scan:
        way = bucket.registration(scroll, number, scan)
    return Umbilicus(file).moved(way)


def profiles(scroll):
    """(n, 2 * REACH + 1) values of the scan across the sheets, from inside
    to outside, in squares that lie anywhere in the scroll."""
    drawn_in = bucket.scan_of(bucket.published(scroll)[0])[0]
    surfaces, scan, level, about = bucket.coarse(scroll, faces.PIXEL, drawn_in)
    line = centre_line(scroll, about["scan"])
    line = line.moved(Frame.scaled(2.0 ** -level))
    # Where the scroll is, from the scan at a coarser level.
    coarse = min(level + 3, COARSEST)
    wide = 2 ** (coarse - level)
    small = Volume(f"{scan.rsplit('/', 1)[0]}/{coarse}", threads=16)
    surfaces, scan = Volume(surfaces, threads=16), Volume(scan, threads=16)
    steps = np.arange(-REACH, REACH + 1)[:, None]

    def squares(z):
        plane = small.read((z // wide, 0, 0),
                           (z // wide + 1, *small.shape[1:]))[0]
        n = SIDE // wide
        rows, columns = (v // n for v in plane.shape)
        full = (plane[:rows * n, :columns * n] > 0).reshape(
            rows, n, columns, n).mean((1, 3)) > 0.9
        found = np.argwhere(full) * SIDE
        random = np.random.default_rng(z)
        return [(z, *corner)
                for corner in random.permutation(found)[:SQUARES].tolist()]

    def square(corner):
        z, *low = corner
        box = (z, *low), (z + 1, *(v + SIDE for v in low))
        sheet, grey = surfaces.read(*box)[0] > 0, scan.read(*box)[0]
        cosine, sine = faces.across(sheet)
        inner = np.zeros(sheet.shape, bool)
        inner[EDGE:-EDGE, EDGE:-EDGE] = True
        y, x = (v[::EVERY] for v in np.nonzero(sheet & (grey > 0) & inner))
        angle = 0.5 * np.arctan2(sine[y, x], cosine[y, x])
        up, right = np.sin(angle), np.cos(angle)
        out = np.stack([y, x], 1) + low - line(z)
        out = (out[:, 0] * up + out[:, 1] * right) / np.hypot(*out.T)
        values = map_coordinates(grey.astype(np.float32), [
            y + steps * up * np.sign(out), x + steps * right * np.sign(out)],
            order=1).T
        return values[(abs(out) > ACROSS) & (values > 0).all(1)]

    shape = np.minimum(surfaces.shape, scan.shape)
    heights = (np.linspace(0.08, 0.92, HEIGHTS) * shape[0]).astype(int)
    with ThreadPoolExecutor(8) as pool:
        corners = [c for some in pool.map(squares, heights) for c in some
                   if all(v + SIDE <= n for v, n in zip(c[1:], shape[1:]))]
        return np.concatenate(list(pool.map(square, corners)))


def learnt(many):
    """The weights that tell inside from outside best, on average over the
    scrolls, from the differences of outside and inside in each."""
    middle = np.mean([d.mean(0) / np.linalg.norm(d.mean(0)) for d in many], 0)
    spread = np.mean([np.cov(d.T) / np.trace(np.cov(d.T)) for d in many], 0)
    slope = np.arange(1, REACH + 1) / np.linalg.norm(np.arange(1, REACH + 1))
    weights = np.linalg.solve(
        REACH * spread + 10 * np.outer(slope, slope) + 0.02 * np.eye(REACH),
        middle)
    return weights / abs(weights).sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scrolls", nargs="*", default=[*LEARN, *OTHERS])
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    values, differences = {}, {}
    for scroll in a.scrolls:
        values[scroll] = v = profiles(scroll)
        differences[scroll] = v[:, REACH + 1:] - v[:, REACH - 1::-1]
        print(scroll, len(v), "places", flush=True)
    results = {}
    if all(scroll in values for scroll in LEARN):
        weights = learnt([differences[scroll] for scroll in LEARN])
        results["weights"] = weights.round(3).tolist()
        print("weights", results["weights"])
    results["scrolls"] = {scroll: {
        "learnt_from": scroll in LEARN, "places": len(d),
        "share_right": round(float((d @ faces.WEIGHTS > 0).mean()), 4),
        "scan_from_inside_to_outside":
            values[scroll].mean(0).round(1).tolist()}
        for scroll, d in differences.items()}
    for scroll, one in results["scrolls"].items():
        print(scroll, f"{one['share_right']:.1%} of places right")
    if a.out:
        a.out.write_text(json.dumps(results, indent=1) + "\n")
