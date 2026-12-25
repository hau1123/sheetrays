"""How much of the writing that the Scroll Prize team's model found in PHerc.
Paris 4 the windings of sheetrays show, and how much of it the published full
fit shows at the same places, as it is and after ``sheetrays settle``.

    sheetrays unroll KIT 80 80 --out flat80
    python paris4_ink.py KIT flat80 ... [--out FILE]
    python paris4_ink.py KIT flat --picture ink.jpg --part 420 1500 3800 6200

Every place of the flat windings is set against the one where the fit passes
nearest to it, on whichever of its windings that is. The predicted ink is the
same for all, so all that differs is where the surfaces are. On a surface that
runs beside its sheet the strokes of the letters fall apart into dots, so what
is measured is the ink in strokes that hold together over a millimetre; the
letters are 2 to 3 mm high. It is measured all round each winding, in three
bands of 2,000 voxels (19 mm) that are the same for all.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

import paris4_data as data
from figures import caption
from paris4_fit import Fit
from paris4_settle import winding
from sheetrays import numbering, shell
from sheetrays.across import normals, settled
from sheetrays.bucket import OPEN_DATA
from sheetrays.paint import paint
from sheetrays.unroll import SPACING
from sheetrays.volume import Volume

INK = OPEN_DATA + (
    "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-"
    "20260926084000-student-v12A-25000-c7766be9-L1.zarr/1")
#: Side of a voxel in mm.
VOXEL = 0.0096
#: Ink counts if it is within so many voxels of a surface; the picture shows
#: the first.
DEPTHS = 3, 6
#: The bands begin at these heights and are so high; the fit reaches from 4,005
#: to 17,747.
BANDS, HIGH = (5000, 10000, 15000), 2000
#: Voxels to the side of a pixel, the least value of ink, of 255, and how long
#: a stroke is at least, in mm.
PIXEL, INKED, LONG = 4, 128, 1.0
#: The fit is looked for no further from a place than this, in voxels, and
#: left out where the winding that passes there does so at few places only.
FAR, RARE = 25, 0.02
#: So many columns of a surface are painted at a time, for want of memory.
WIDE = 1024


class Once(Volume):
    """A volume of which every chunk is fetched only once."""

    def __init__(self, path):
        self.fetched = {}
        super().__init__(path)

    def _get(self, key):
        if key not in self.fetched:
            self.fetched[key] = super()._get(key)
        return self.fetched[key]


def passing(fit, grid):
    """The windings of the fit that pass a surface, and the next on both
    sides, by their numbers, cut down to where the surface is."""
    known = grid[np.isfinite(grid).all(-1)]
    some = np.stack([axis[::8, ::8] for axis in (fit.z, fit.y, fit.x)], -1)
    row, column = np.nonzero((some > 0).all(-1))
    away, k = cKDTree(some[row, column]).query(known[::97])
    number, often = np.unique(np.floor(
        fit.winding[8 * column[k[away < 160]]]), return_counts=True)
    number = number[often > 0.005 * often.sum()].astype(int)
    low, high = known.min(0) - 4 * FAR, known.max(0) + 4 * FAR
    out = {}
    there = set(np.floor(fit.winding).astype(int).tolist())
    for number in sorted({n + k for n in number for k in (-1, 0, 1)} & there):
        mesh = winding(fit, number)
        here = np.nonzero(((mesh > low) & (mesh < high)).all(-1))
        if len(here[0]):
            out[number] = mesh[tuple(slice(a.min(), a.max() + 1)
                                     for a in here)].copy()
    return out


def beside(windings, grid, facing):
    """How far across the sheet the nearest of some windings passes from every
    place of a surface, along the unit vectors ``facing``, nan where it is not
    within FAR or is one that passes at fewer than RARE of the places; and
    which places of each winding that are."""
    known = np.isfinite(grid + facing).all(-1)
    place, facing = grid[known], facing[known]
    near, step = np.full(len(place), np.inf), np.full(len(place), np.nan)
    name, node = np.full(len(place), -1), np.zeros((2, len(place)), int)
    for number, mesh in windings.items():
        across = normals(mesh)
        there = np.stack(np.nonzero(np.isfinite(mesh + across).all(-1)))
        away, k = cKDTree(mesh[tuple(there)]).query(
            place, distance_upper_bound=2 * FAR)
        mine = np.flatnonzero(away < near)
        near[mine], name[mine] = away[mine], number
        node[:, mine] = there[:, k[mine]]
        at = tuple(node[:, mine])
        # Where the line across the sheet meets the fit, taken as flat there.
        slant = (across[at] * facing[mine]).sum(-1)
        step[mine] = ((mesh[at] - place[mine]) * across[at]).sum(
            -1) / np.where(abs(slant) < 0.5, np.nan, slant)
    step[~(abs(step) < FAR)] = np.nan
    used, hit = {}, name >= 0
    for number, often in zip(*np.unique(name[hit], return_counts=True)):
        if often < RARE * hit.sum():
            step[name == number] = np.nan
            continue
        used[number] = np.zeros(windings[number].shape[:2], bool)
        used[number][tuple(node[:, name == number])] = True
    out = np.full(known.shape, np.nan)
    out[known] = step
    return out, used


def surfaces(fit, grid):
    """The published full fit where it passes nearest to every place of a
    surface, the same after ``sheetrays settle``, and the surface itself, all
    of them only where the fit is near."""
    facing = normals(grid)
    windings = passing(fit, grid)
    off, used = beside(windings, grid, facing)
    volume, moved = Once(data.SURFACES), {}
    for number, here in used.items():
        here = ndimage.binary_dilation(here, np.ones((3, 3)), 10)
        part = ndimage.find_objects(here.astype(np.uint8))[0]
        moved[number] = settled(volume, np.where(
            here[part][..., None], windings[number][part], np.nan), [
            windings[k] for k in (number - 1, number + 1) if k in windings])[0]
    after, _ = beside(moved, grid, facing)
    there = np.isfinite(off) & np.isfinite(after)
    grid = np.where(there[..., None], grid, np.nan)
    return (grid + off[..., None] * facing, grid + after[..., None] * facing,
            grid), abs(off[there]), abs(after[there])


def painted(ink, *surfaces):
    """Pictures of the ink on surfaces that lie beside each other, for each of
    DEPTHS. They are painted at once, as all need the same part of ``ink``."""
    step = SPACING // PIXEL
    rows, columns = surfaces[0].shape[:2]
    between = np.full((rows, 2, 3), np.nan)
    parts = []
    for left in range(0, columns - 1, WIDE):
        wide = min(WIDE, columns - 1 - left)
        value = paint(ink, np.concatenate([
            part for surface in surfaces
            for part in (surface[:, left:left + wide + 1], between)], 1),
            across=SPACING, pixel=PIXEL, depth=DEPTHS)
        parts.append([value[..., k:k + wide * step] for k in (
            np.arange(len(surfaces)) * (wide + 3) * step)])
    return [np.concatenate(part, -1) for part in zip(*parts)]


def strokes(value):
    """The area of the strokes of a picture of ink, in mm2."""
    inked = ndimage.uniform_filter(value.astype(np.float32), 3) >= INKED
    part, _ = ndimage.label(inked, np.ones((3, 3)))
    long = [max(side.stop - side.start for side in box) * PIXEL * VOXEL >= LONG
            for box in ndimage.find_objects(part)]
    return np.r_[False, long][part].sum() * (PIXEL * VOXEL) ** 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("flat", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--picture", type=Path)
    parser.add_argument("--part", type=int, nargs=4, help="top, bottom, left "
                        "and right of the picture in the painted winding")
    a = parser.parse_args()
    fit = Fit(numbering.Kept(a.kit / "layers").centre)
    ink = Volume(INK)
    if a.picture:
        top, bottom, left, right = (n * PIXEL // SPACING for n in a.part)
        shown, _, _ = surfaces(fit, shell.read_tifxyz(a.flat[0])[
            top:bottom + 1, left:right + 1])
        parts = [caption(Image.fromarray(255 - np.minimum(
            value[0] * 1.7, 255).astype(np.uint8)).convert("RGB"), name, 40)
            for value, name in zip(painted(ink, *shown), (
                "the published full fit", "the same after sheetrays settle",
                "sheetrays, no fit"))]
        wide, high = parts[0].size
        picture = Image.new("RGB", (wide, 3 * high + 32), "white")
        for k, part in enumerate(parts):
            picture.paste(part, (0, k * (high + 16)))
        picture.resize((1600, round(picture.height * 1600 / wide)),
                       Image.LANCZOS).save(a.picture, quality=86)
        return
    out = {}
    for folder in a.flat:
        whole = shell.read_tifxyz(folder)
        off, after = [], []
        area = np.zeros((3, len(DEPTHS)))
        for low in BANDS:
            inside = (whole[..., 0] >= low) & (whole[..., 0] < low + HIGH)
            rows = np.flatnonzero(inside.any(1))
            rows = slice(rows[0], rows[-1] + 1)
            shown, *way = surfaces(fit, np.where(
                inside[rows, :, None], whole[rows], np.nan))
            off.append(way[0])
            after.append(way[1])
            area += [[strokes(value) for value in values]
                     for values in painted(ink, *shown)]
        out[json.loads((folder / "meta.json").read_text())["uuid"]] = {
            "places": sum(map(len, off)),
            "voxels from the windings, median": {
                name: round(float(np.median(np.concatenate(k))), 2)
                for name, k in (("the fit", off), ("the settled fit", after))},
            "mm2 of ink in strokes": {
                f"within {depth} voxels of {name}": round(value, 1)
                for name, values in zip(
                    ("the fit", "the settled fit", "the windings"), area)
                for depth, value in zip(DEPTHS, values)}}
        print(folder.name, json.dumps(list(out.values())[-1]), flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
