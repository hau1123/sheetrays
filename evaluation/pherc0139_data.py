"""The wraps that people traced in PHerc. 0139, strung together.

Wraps w023 to w059 were traced one after another, so together they are one
long sheet.
"""

from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tifffile
from scipy.spatial import cKDTree

from sheetrays import numbering
from sheetrays.bucket import OPEN_DATA, listing
from sheetrays.web import load

SCAN = "20250728140407"
#: w042 repeats w041, and w045 and w046 change sheets on the way.
FAULTY = (42, 45, 46)


def sheet(prefix):
    """zyx grid of one traced sheet."""
    axes = [tifffile.imread(io.BytesIO(load(OPEN_DATA + prefix + c + ".tif")))
            for c in "zyx"]
    grid = np.stack(axes, -1).astype(np.float32)
    grid[(grid <= 0).any(-1)] = np.nan
    return grid


def sheets():
    """The grids of the traced wraps by their number."""
    found = {}
    for segment in listing("PHerc0139/segments/"):
        number = re.search(r"-w0*(\d+)[_-]", segment.rstrip("/"))
        if not number or int(number.group(1)) in FAULTY:
            continue
        for mesh in listing(segment + "mesh/"):
            if f"-on-{SCAN}-" in mesh and mesh.endswith(".tifxyz/") \
                    and "-t2" not in mesh:
                found[int(number.group(1))] = mesh
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(found, pool.map(sheet, found.values())))


def section(grid, z, centre):
    """A traced sheet (rows along z) in a plane: the angle about the centre,
    counted on over whole turns and rising outward (PHerc. 0139 turns
    anticlockwise), and the distance from the centre."""
    up = grid[:-1, :, 0] - z
    down = grid[1:, :, 0] - z
    row, column = np.nonzero((up <= 0) & (down > 0) | (up > 0) & (down <= 0))
    first = np.unique(column, return_index=True)[1]
    row, column = row[first], column[first]
    part = (z - grid[row, column, 0]) / (grid[row + 1, column, 0]
                                         - grid[row, column, 0])
    at = grid[row, column] + part[:, None] * (grid[row + 1, column]
                                              - grid[row, column])
    y, x = (at[:, 1:] - centre).T
    turn, radius = -np.unwrap(np.arctan2(y, x)), np.hypot(y, x)
    inward = len(turn) > 1 and turn[0] > turn[-1]
    return (turn[::-1], radius[::-1]) if inward else (turn, radius)


def joined(traced, z, centre, meet=4.0):
    """The traced wraps in a plane, strung together to one long sheet: a list
    of (angle, distance from the centre). Each wrap goes on where the one
    before ends and covers a bit of it again; where the two are more than
    `meet` voxels apart there, or do not overlap, a new string begins."""
    strings = []
    for number in sorted(traced):
        turn, radius = section(traced[number], z, centre)
        if len(turn) < 2:
            continue
        if strings:
            before, reach = strings[-1]
            turn += 2 * np.pi * np.round((before[-1] - turn[0]) / 2 / np.pi)
            both = np.linspace(max(turn[0], before[-1] - np.pi), before[-1])
            late = before > both[0] - 0.1
            if turn[0] < before[-1] and late.sum() > 1 and np.median(abs(
                    np.interp(both, turn, radius)
                    - np.interp(both, before[late], reach[late]))) < meet:
                new = turn > before[-1]
                strings[-1] = (np.r_[before, turn[new]],
                               np.r_[reach, radius[new]])
                continue
        strings.append((turn, radius))
    return strings


class Traced:
    """The windings of places by the traced wraps, in our count."""

    def __init__(self, centre):
        self.centre, self.sheets = centre, sheets()

    def numbers(self, places, near):
        """The number of each place that is so near a wrap, or nan. Those of
        wraps that are not strung together differ by a thousand or more."""
        out = np.full(len(places), np.nan)
        for z in np.unique(places[:, 0]):
            here = np.flatnonzero(places[:, 0] == z)
            y, x = self.centre(float(z))
            string, at = [], []
            for n, (turn, radius) in enumerate(joined(self.sheets, z, (y, x))):
                fine = np.arange(4 * len(turn) - 3) / 4
                turn, radius = (np.interp(fine, np.arange(len(v)), v)
                                for v in (turn, radius))
                at.append(np.stack([y - radius * np.sin(turn),
                                    x + radius * np.cos(turn)], 1))
                string.append(np.stack([turn / (2 * np.pi),
                                        np.full(len(turn), 1000 * n)], 1))
            if not at:
                continue
            away, k = cKDTree(np.concatenate(at)).query(places[here, 1:])
            turn, first = np.concatenate(string)[k].T
            # Our count begins anew on the other side of the umbilicus.
            whole = turn - 0.5 + numbering.turns(places[here], self.centre)
            out[here] = np.where(away < near, np.rint(whole) + first, np.nan)
        return out
