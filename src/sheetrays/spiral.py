"""Hand numbered windings to villa's spiral fitter, in its own count.

The fitter counts windings from the inside out along the sheet, as we do, but
for it a new one begins where the sheet passes another side of the umbilicus.
So its number for a place may be one higher than the one that the strands got.
Whatever leaves this program is in the count of the fitter.

The fitter follows patches, which are pieces of sheets, and marks, which tell
the winding of a point on a patch. For PHerc. Paris 4 people made both. Here
windings that were laid flat (see unroll.py) are cut into patches wherever
strands show them, and each patch gets a mark in its middle.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from .numbering import turns
from .shell import identity_of, write_tifxyz

#: Of the rows and columns of a strip a patch takes every so many-th.
EVERY = 2
#: The longest side of a patch in rows or columns of its own.
SIDE = 64
#: Patches with fewer points than this are left out.
LEAST = 100
#: How much of strands a patch must have close by (see Unrolled.shown).
NEAR = 0.3


class Renumbered:
    """Call it with places zyx in voxels of the surfaces to learn what has to
    be added to our number of a winding there, 0 or 1, for the fitter's."""

    def __init__(self, frame, centre, sense):
        self.frame, self.centre, self.sense = frame, centre, sense
        self.there = centre.moved(frame)
        self.outward = -sense if frame.mirrors else sense
        z = centre.line[:, 0].mean()
        angle = 2 * np.pi * (np.arange(720) + 0.5) / 720
        y, x = centre(z)
        phase = self._phase(np.stack([np.full(720, z), y + 1e3 * np.sin(angle),
                                      x + 1e3 * np.cos(angle)], 1))
        self.offset = np.angle(np.exp(2j * np.pi * phase).sum()) / (2 * np.pi)
        self.offset -= np.rint(self.offset - phase).min()

    def turn(self, points):
        """The angle in the fitter's spiral, in turns from 0 to 1. It rises
        on the way outward along the sheet."""
        points = self.frame.points(points)
        off = points[:, 1:] - self.there(points[:, 0])
        return np.arctan2(off[:, 0], -self.outward * off[:, 1]) \
            / (2 * np.pi) % 1

    def begins(self, z):
        """The angle at which a winding begins for the fitter, at a height z of
        the surfaces, in turns as we measure them."""
        middle = self.frame.points([[z, *self.centre(z)]])
        away = middle + [[0, 0, -1e3 * self.outward]]
        return float(turns(self.frame.inverse().points(away), self.centre)[0])

    def _phase(self, points):
        # Along the sheet number - sense * turn rises evenly here, and there
        # number + turn. The two differ by a whole number and the same rest
        # everywhere.
        return self.sense * turns(points, self.centre) + self.turn(points)

    def __call__(self, points):
        return np.rint(self.offset - self._phase(points)).astype(int)


def patches(strip):
    """Cut a strip of windings into pieces that strands show: (places zyx as
    a grid with nan where there is nothing, place of a mark in its middle, and
    how far along the sheet that is, in windings of the fitter)."""
    grid = strip.points()[::EVERY, ::EVERY]
    shown = strip.shown(NEAR)[::EVERY, ::EVERY]
    along = strip.along[::EVERY]
    ends = np.flatnonzero(np.diff(np.floor(along))) + 1
    for a, b in zip(np.r_[0, ends], np.r_[ends, len(along)]):
        for i in range(0, len(grid), SIDE):
            for j in range(a, b, SIDE):
                here = slice(i, i + SIDE), slice(j, min(j + SIDE, b))
                parts, count = label(shown[here])
                size = np.bincount(parts.ravel(), minlength=count + 1)
                for part in np.flatnonzero(size[1:] >= LEAST) + 1:
                    mine = parts == part
                    inner = distance_transform_edt(np.pad(mine, 1))[1:-1, 1:-1]
                    row, column = np.unravel_index(inner.argmax(), mine.shape)
                    yield (np.where(mine[..., None], grid[here], np.nan),
                           grid[here][row, column], along[here[1]][column])


def write(folder, strips, frame, renumbered, spacing, **more):
    """Write the patches of some strips and the file of their marks to a
    folder, in voxels of the fitted volume. ``more`` goes into the description
    of everything. Returns how many patches there are."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    marks, count = {}, 0
    for strip in strips:
        for grid, middle, along in patches(strip):
            count += 1
            number = int(np.rint(along - renumbered.turn(middle[None])[0]))
            name = f"w{number:03d}_{count:05d}"
            write_tifxyz(folder / name, frame.points(grid),
                         EVERY * spacing * frame.size,
                         identity_of(name, grid), name=name, **more)
            marks.setdefault(number, []).append(
                (count, frame.points(middle)[::-1]))
    space = uuid.uuid5(uuid.NAMESPACE_URL, "sheetrays:marks")
    (folder / "abs_winding.json").write_text(json.dumps({
        "vc_pointcollections_json_version": "1", **more,
        "collections": {str(number): {
            "name": f"winding {number}",
            "uuid": str(uuid.uuid5(space, str(number))),
            "color": [1.0, 0.5, 0.0],
            "metadata": {"winding_is_absolute": True},
            "points": {str(k): {"p": place.round(2).tolist(),
                                "wind_a": float(number), "creation_time": 0}
                       for k, place in found}}
            for number, found in sorted(marks.items())}}) + "\n")
    return count
