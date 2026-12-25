"""The same lines of text on a published segment and on windings that were laid
flat without a fit, and how well the two readings agree.

    sheetrays unroll KIT 24 25 --z 7000 9800 --out flat
    sheetrays layers flat SCAN.zarr/0 --out layers.zarr
    python read_ink.py layers.zarr reader-v4.pth --out ink.tif
    python figure_letters.py KIT flat ink.tif --out letters.jpg

KIT is that of PHerc. 0211. The published segment came from a spiral fit and
was refined and extended by hand; its ink was read by the same model.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import binary_closing, map_coordinates
from scipy.spatial import cKDTree

from figures import caption
from sheetrays import shell
from sheetrays.across import normals
from sheetrays.bucket import OPEN_DATA, listing
from sheetrays.web import load

SEGMENT = "PHerc0211/segments/20261028201525-crop1711-lines123-v9/"
MODEL = "-reader-v4-"
#: A pixel of the picture is as many of the readings.
SHRINK = 4
#: Places on the two surfaces belong together up to so many voxels across the
#: sheet, and the published grid is made finer so many times to find them.
NEAR, FINER = 8, 5


def one(prefix, *words):
    """The only object under a prefix with these words in its name."""
    found, = [key for key in listing(prefix)
              if all(word in key for word in words)]
    return found


def published():
    """The published surface, its reading, and the pixels from node to node."""
    mesh = one(SEGMENT + "mesh/", "-on-", ".tifxyz")
    grid = np.stack([tifffile.imread(io.BytesIO(load(
        OPEN_DATA + mesh + c + ".tif"))) for c in "zyx"], -1).astype(float)
    grid[(grid <= 0).any(-1)] = np.nan
    ink = Image.open(io.BytesIO(load(OPEN_DATA + one(
        SEGMENT + "ink-detection/", MODEL))))
    scale = json.loads(load(OPEN_DATA + mesh + "meta.json"))["scale"]
    return grid, np.array(ink), 1 / np.array(scale[::-1])


def together(grid, other):
    """For every node of a surface: how far the other one is from it across
    the sheet, and where on the other grid that is; NaN where that is more
    than 40 voxels."""
    at = np.mgrid[0:len(other) - 1:1 / FINER, 0:other.shape[1] - 1:1 / FINER]
    fine = np.stack([map_coordinates(other[..., k], at, order=1,
                                     cval=np.nan) for k in range(3)], -1)
    good = np.isfinite(fine[..., 0])
    fine, at = fine[good], at[:, good]
    facing = normals(grid)
    known = np.isfinite(grid).all(-1) & np.isfinite(facing).all(-1)
    near, k = cKDTree(fine).query(grid[known], distance_upper_bound=40)
    hit = np.isfinite(near)
    k = k[hit]
    way = fine[k] - grid[known][hit]
    off = (way * facing[known][hit]).sum(-1)
    beside = np.linalg.norm(way - off[:, None] * facing[known][hit], axis=-1)
    out = np.full((3, *known.shape), np.nan)
    rows, columns = np.nonzero(known)
    hit = np.flatnonzero(hit)[beside < 4]
    out[:, rows[hit], columns[hit]] = np.r_[
        abs(off[None]), at[:, k]][:, beside < 4]
    return out


def covered(at, shape):
    """Which nodes of the other grid lie on a surface, by the rows and columns
    ``at`` which its own nodes, some 20 voxels apart, have on that grid."""
    out = np.zeros(shape, bool)
    there = np.isfinite(at[0])
    out[tuple(np.rint(p[there]).astype(int) for p in at)] = True
    return binary_closing(np.pad(out, 8), np.ones((9, 9)))[8:-8, 8:-8]


def lengths(place, pixels):
    """How long pieces of a surface of some 100 voxels, down and along it, are
    where they lie on another one: ``place`` is the (row, column) there, in
    voxels, of every node, and ``pixels`` are the voxels between nodes."""
    out = []
    for axis, step in enumerate(pixels):
        few = round(100 / step)
        way = np.moveaxis(place, axis + 1, 0)
        out.append(np.hypot(*np.moveaxis(way[few:] - way[:-few], 1, 0))
                   / (few * step))
    out = np.concatenate([k.ravel() for k in out])
    return out[np.isfinite(out)]


def shown(ink):
    """A reading as a picture, stretched as the author of the model does."""
    height, width = (n // SHRINK for n in ink.shape)
    small = np.array(Image.fromarray(ink).resize((width, height), Image.BOX))
    low, high = np.percentile(small[small > 0], (65, 99.3))
    value = np.clip((small - low) / (high - low), 0, 1)
    return Image.fromarray((255 * (1 - value)).astype(np.uint8)).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kit", type=Path)
    parser.add_argument("flat", type=Path)
    parser.add_argument("ink", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()

    grid, ours = shell.read_tifxyz(a.flat), tifffile.imread(a.ink)
    theirs, ink, pixels = published()
    step = np.divide(ours.shape, np.subtract(grid.shape[:2], 1))
    off, *at = together(theirs, grid)
    there = np.isfinite(theirs).all(-1)
    same = off < NEAR
    place = [p[same] * n for p, n in zip(at, step)]
    one, two = (map_coordinates(
        np.array(Image.fromarray(picture).resize(
            np.array(picture.shape)[::-1] // 16, Image.BOX), float),
        np.array(where) / 16 - 0.5, order=1, mode="nearest")
        for picture, where in (
            (ours, place),
            (ink, [p * n for p, n in zip(np.nonzero(same), pixels)])))
    longer = lengths(np.where(same, [p * n for p, n in zip(at, step)],
                              np.nan), pixels)
    print(json.dumps({
        "places": int(there.sum()),
        **{f"within {k} voxels": round(float((off[there] < k).mean()), 3)
           for k in (2, 3, 4, 8)},
        "lengths against those on the segment, 5th to 95th percentile": [
            round(float(k), 3) for k in np.percentile(longer, (5, 50, 95))],
        "correlation of the readings within 8 voxels": round(
            float(np.corrcoef(one, two)[0, 1]), 3)}, indent=1))

    # Of the flat windings only what lies on the published segment is shown.
    mask = Image.fromarray(covered(at, grid.shape[:2]))
    ours = np.where(mask.resize(ours.shape[::-1]), ours, 0)
    first, last = json.loads(
        (a.flat / "meta.json").read_text())["uuid"].split("_")[1:]
    (top, bottom), (left, right) = (
        np.percentile(p, (2, 98)).astype(int) for p in place)
    parts = [caption(shown(ink), "published segment, refined by hand", 18),
             caption(shown(ours[max(top - 150, 0):bottom + 150,
                                max(left - 150, 0):right + 150]),
                     f"windings {first} and {last} of sheetrays, no fit, no "
                     "hand work", 18)]
    wide = max(part.width for part in parts)
    picture = Image.new("RGB", (wide, sum(p.height + 8 for p in parts) - 8),
                        "white")
    high = 0
    for part in parts:
        picture.paste(part, (0, high))
        high += part.height + 8
    picture.save(a.out, quality=88)


if __name__ == "__main__":
    main()
