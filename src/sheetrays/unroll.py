"""Lay windings flat, straight from the numbered strands and without a fit.

A winding is the surface through all strands that carry its number. Seen from
the umbilicus it is a distance for every angle and height. The strands across
the scroll give that distance every fifty voxels or so of its height, and
between them it is drawn smoothly.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .numbering import EVERY, turns

#: Voxels between two rows, and about so many between two columns.
SPACING = 8
#: Angles at which the map is asked for the radius of a winding.
FINE = 480
#: The surface is drawn to the strands in steps, ever finer: the blur, in rows
#: and columns, and how far off a strand may be to count, in voxels. Rows stay
#: blurred enough to lead from one plane of strands to the next. All strands
#: count until the surface is where most of them are, however much the sheet
#: is crumpled, and only then are those left out that lie elsewhere.
STEPS = ((24, 24), np.inf), ((12, 12), np.inf), ((6, 6), np.inf), \
    ((3, 3), np.inf), ((3, 1.5), np.inf), ((3, 0.75), np.inf), \
    ((3, 0.4), np.inf), ((3, 0.4), 24.0), ((3, 0.4), 12.0), ((3, 0.4), 6.0)


class Unrolled:
    """Windings ``first`` to ``last`` as one strip. Rows go up the scroll and
    columns along the winding, with rising angle atan2(y, x)."""

    def __init__(self, lines, windings, first, last, begin, end, renumbered):
        """``lines`` are the :class:`numbering.Lines` of a kit and
        ``windings`` is its map; heights are in voxels of the surfaces.
        ``first`` and ``last`` are in the count of the fitter, to which
        :class:`spiral.Renumbered` leads."""
        self.centre, self.sense = windings.centre, windings.sense
        middle = (begin + end) / 2
        # The strip begins where a winding does for the fitter, with the first
        # one or the last, whichever the angle rises from.
        start = renumbered.begins(middle)
        turn = 2 * np.pi * (start + 1e-3 - 0.5)
        y, x = self.centre(middle)
        shift = renumbered(np.array([[middle, y + 1e3 * np.sin(turn),
                                      x + 1e3 * np.cos(turn)]]))[0]
        count = last - first + 1
        #: Our number of the winding there, and how many of ours are met.
        self.inner = (first if self.sense < 0 else last) - int(shift)
        self.count = int(np.ceil(start + count))
        self.heights = np.arange(begin, end, SPACING, dtype=float)
        # Columns are even steps along the strip: first as the map has it
        # halfway up, and then as it is drawn, at most heights.
        self.turn = start + (np.arange(2000 * count) + 0.5) / 2000
        self.radius = self._guess(windings, [middle], self.turn)
        found = self._strands(lines, begin, end)
        for _ in range(2):
            across = np.diff(self.radius, prepend=self.radius[:, :1])
            along = 2 * np.pi * np.diff(self.turn, prepend=self.turn[0])
            length = np.cumsum(np.median(np.hypot(
                across, along * self.radius), 0))
            #: The angle of each column in turns, from our first winding.
            self.turn = np.interp(np.arange(0, length[-1], SPACING), length,
                                  self.turn)
            self.radius = self._guess(windings, self.heights, self.turn)
            #: How many voxels of strands there are at each place.
            self.seen = self._drawn(*found)
        #: So many columns go once round, in the mean.
        self.once = len(self.turn) / (self.turn[-1] - self.turn[0])
        #: How far along the sheet each column is, in windings of the fitter.
        self.along = first + self.turn - start if self.sense < 0 \
            else last + 1 - (self.turn - start)

    def _guess(self, windings, heights, turn):
        """Radii of the strip in the map, (height, turn)."""
        number = self.inner - self.sense * np.arange(self.count)
        some = (np.arange(FINE) + 0.5) / FINE
        radii = windings.radius(number, 2 * np.pi * (some - 0.5))
        # Where the map ends before a winding, its radius is taken from the
        # nearest planes that have it.
        index = np.arange(len(radii))
        for a, q in np.argwhere(np.isnan(radii).any(0)):
            column = radii[:, a, q]
            good = np.isfinite(column)
            if good.any():
                column[:] = np.interp(index, index[good], column[good])
        plane = np.interp(heights, windings.heights, index)
        low = np.minimum(plane.astype(int), max(len(index) - 2, 0))
        high = np.minimum(low + 1, len(index) - 1)
        part = (plane - low)[:, None, None]
        radii = (1 - part) * radii[low] + part * radii[high]
        whole = np.floor(turn).astype(int)
        out = np.empty((len(heights), len(turn)))
        for q in range(self.count):
            here = slice(*np.searchsorted(whole, (q, q + 1)))
            for row, line in zip(out, radii[..., q]):
                row[here] = np.interp(turn[here] - q, some, line)
        return out

    def _strands(self, lines, begin, end):
        """Row, angle in turns and radius of the points of strands on the
        strip."""
        points, number = lines.near(
            (self.inner, self.inner - self.sense * (self.count - 1)),
            begin, end)
        off = points[:, 1:] - self.centre(points[:, 0])
        turn = (self.inner - number) * self.sense + turns(points, self.centre)
        here = (turn >= self.turn[0]) & (turn <= self.turn[-1])
        row = np.rint((points[here, 0] - begin) / SPACING).astype(int)
        return (np.minimum(row, len(self.heights) - 1), turn[here],
                np.hypot(*off[here].T))

    def _drawn(self, row, turn, radius):
        """Draw the strip to the strands, and count these."""
        shape = self.radius.shape
        column = np.rint(np.interp(turn, self.turn, np.arange(
            len(self.turn)))).astype(int)
        cell = row * shape[1] + column

        def total(value):
            return np.bincount(cell, value, self.radius.size).reshape(shape)

        for blur, far in STEPS:
            off = radius - self.radius[row, column]
            near = abs(off) < far
            amount = gaussian_filter(total(near), blur, mode="nearest")
            self.radius += gaussian_filter(total(off * near), blur,
                                           mode="nearest") / (amount + 1e-3)
        near = abs(radius - self.radius[row, column]) < STEPS[-1][1]
        return EVERY * total(near)

    def points(self):
        """The strip as a (row, column, 3) grid of zyx voxels."""
        angle = 2 * np.pi * (self.turn - 0.5)
        middle = self.centre(self.heights)
        return np.stack([
            np.broadcast_to(self.heights[:, None], self.radius.shape),
            middle[:, :1] + self.radius * np.sin(angle),
            middle[:, 1:] + self.radius * np.cos(angle)], -1)

    def shown(self, least=0.02):
        """Where the strip has strands close by: within some 70 voxels, or 40
        with ``least`` at 0.3."""
        return gaussian_filter(self.seen, 3) > least
