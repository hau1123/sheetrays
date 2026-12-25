"""The numbers of a kit of PHerc. Paris 4 and the published full fit of the
scroll, against the lines on which people counted and against each other.

    python evaluation/paris4_fit.py KIT

The Scroll Prize team fitted a spiral to the whole scroll on a graphics card,
to verified patches, traced fibres and these very lines, and published its
windings 10 to 135 as one sheet. The kit is made without any of them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

import paris4_data as data
from paris4_whole import SPANS, gather
from places import numbers_at
from sheetrays import numbering

MESH = "PHercParis4/segments/20260926044226-spiral-output-generation-19/"
#: A place is on the sheet of the fit if that passes so close by, in voxels.
NEAR = 6.0
#: Windings of the fit by which pairs of marks are told apart.
RINGS = (10, 40), (40, 60), (60, 80), (80, 100), (100, 136)
#: Neighbours in the mesh are not further apart than this.
STEP = 45
#: Numbers are compared so far apart along a strand, and the side of a voxel
#: of the kit; both in millimetres.
FURTHER, VOXEL = 5, 0.0096


class Fit:
    """The published sheet: a mesh with rows across the scroll and columns
    along it, and for each column how many windings it is from the inside,
    with the part of a turn."""

    def __init__(self, centre):
        self.centre = centre
        self.z, self.y, self.x, label = (tifffile.memmap(
            data.get(f"mesh/{k}.tif", MESH), mode="r")
            for k in ("z", "y", "x", "windings"))
        self.high = self.z.max(1)
        self.low = np.where(self.z > 0, self.z, np.inf).min(1)
        row = len(self.z) // 2
        places = np.stack([self.z[row], self.y[row], self.x[row]], 1)
        good = np.flatnonzero(places[:, 0] > 0)
        turn = np.unwrap(numbering.turns(places[good].astype(float), centre),
                         period=1)
        label = np.array(label[row])[good]
        known = label >= 0
        #: Whether the angle rises on the way outward along the sheet.
        self.rises = np.sign(np.polyfit(label[known], turn[known], 1)[0])
        # The labels count from the positive x axis, as the angles do.
        turn *= self.rises
        turn += np.median(label[known] - np.floor(turn[known]))
        self.winding = np.interp(np.arange(len(places)), good, turn)

    def across(self, height):
        """Where the sheet passes a height: places (y, x) some five voxels
        apart, and the winding at each."""
        rows = np.flatnonzero(
            (np.minimum(self.low[:-1], self.low[1:]) <= height)
            & (np.maximum(self.high[:-1], self.high[1:]) >= height))
        a, b = self.z[rows], self.z[rows + 1]
        r, column = np.nonzero(((a <= height) != (b <= height))
                               & (a > 0) & (b > 0))
        order = np.lexsort((r, column))
        r, column = r[order], column[order]
        part = (height - a[r, column]) / (b[r, column] - a[r, column])
        r = rows[r]
        y, x = (v[r, column] * (1 - part) + v[r + 1, column] * part
                for v in (self.y, self.x))
        sheet = np.stack([y, x, self.winding[column]], 1).astype(float)
        k = np.flatnonzero((np.diff(column) == 1) & (np.hypot(
            np.diff(y), np.diff(x)) < STEP))
        sheet = np.concatenate([sheet] + [
            (1 - f) * sheet[k] + f * sheet[k + 1] for f in (.25, .5, .75)])
        return sheet[:, :2], sheet[:, 2]

    def at(self, places):
        """For each place the winding of the sheet that passes nearest to it,
        with the part of a turn, its number in our count but for a constant,
        and how far off the sheet is."""
        winding, away = np.full((2, len(places)), np.nan)
        turn = self.rises * numbering.turns(places, self.centre)
        order = np.argsort(places[:, 0], kind="stable")
        heights, begin = np.unique(places[order, 0], return_index=True)
        for height, here in zip(heights, np.split(order, begin[1:])):
            sheet, along = self.across(height)
            if len(sheet) == 0:
                continue
            away[here], k = cKDTree(sheet).query(places[here, 1:])
            winding[here] = turn[here] + np.rint(along[k] - turn[here])
        return winding, np.rint(winding - turn), away

    def numbers(self, places, near):
        """The number of each place in our count, or nan where no winding from
        10 to 80 is so near. Further out the fit is not to be relied on."""
        winding, number, away = self.at(places)
        known = (away < near) & (winding >= 10) & (winding < 80)
        return np.where(known, number, np.nan)


def pieces(fit, kept):
    """The strands in the planes across against the sheet of the fit: a row
    for every piece with the layer, the winding of the sheet, how far off it
    is, the number the piece has by the fit and the one it has in the kit;
    then how far it is to the next row if that goes on along the strand, else
    nan, and by how much numbers have to change on the way, as the angle
    passes from one turn to the next."""
    out = []
    for k in range(len(kept)):
        layer, number = kept.layer(k)
        across = np.flatnonzero(layer.axis[layer.first[:-1]] == 0)
        if len(across) == 0:
            continue
        middle = layer.middle()[across].astype(float)
        winding, by_fit, away = fit.at(middle)
        further = np.linalg.norm(np.diff(middle, axis=0, append=np.nan),
                                 axis=1)
        further[~(np.diff(across, append=-1) == 1)
                | ~np.r_[layer.follows, False][across + 1]] = np.nan
        begin = np.r_[layer.first[across[1:]], layer.first[across[-1]]]
        passed = kept.sense * np.rint(
            layer.turn[begin] - layer.turn[np.maximum(begin - 1, 0)])
        out.append(np.stack([np.full(len(across), k), winding, away, by_fit,
                             number[across], further, passed], 1))
        print(f"layer {k + 1} of {len(kept)}", end="\r", flush=True)
    return np.concatenate(out)


def further_on(further, least):
    """Pairs of rows of :func:`pieces`: from each the first on the same strand
    that is at least so many voxels further along it."""
    goes = np.isfinite(further)
    strand = np.r_[0, np.cumsum(~goes[:-1])]
    # Strands are laid end to end, with more than enough room between them.
    way = np.r_[0, np.cumsum(np.where(goes, further, 4 * least))[:-1]]
    two = np.searchsorted(way, way + least)
    one = np.flatnonzero(two < len(way))
    one = one[strand[two[one]] == strand[one]]
    return one, two[one]


def on_lines(lines, fit, kit, centre, sense):
    """Pairs of marks on the lines on which people counted: a row with the
    line, how many windings the two are apart, the winding of the inner one in
    the fit, and how many windings too many the fit and the kit have between
    them."""
    places = np.concatenate([p for p, _ in lines])
    winding, by_fit, away = fit.at(places)
    by_fit[away > NEAR] = np.nan
    turn = numbering.turns(places, centre)
    rows, at = [], 0
    for line, (points, marked) in enumerate(lines):
        i, j = np.triu_indices(len(points), 1) + np.array(at)
        apart = marked[j - at] - marked[i - at]
        at += len(points)
        i, j = np.where(apart > 0, i, j), np.where(apart > 0, j, i)
        passed = sense * np.rint(turn[j] - turn[i])
        rows.append(np.stack(
            [np.full(len(i), line), abs(apart),
             np.minimum(winding[i], winding[j]),
             *(v[j] - v[i] - passed - abs(apart) for v in (by_fit, kit))],
            1)[apart != 0])
    rows = np.concatenate(rows)
    return rows[np.isfinite(rows).all(1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    kept = numbering.Kept(a.kit / "layers")
    fit = Fit(kept.centre)
    assert fit.rises == -kept.sense, "the two disagree on the sense"
    out = {"lines": {}, "whole_lines": {}, "along": {}, "layers": {}}

    groups = gather(kept.centre, 600)
    found = numbers_at(a.kit / "layers", data.SURFACES, np.concatenate(
        [p for g in groups.values() for p, _ in g]))
    lines = groups["lines"]                    # they come first
    rows = on_lines(lines, fit, found[:sum(len(p) for p, _ in lines)],
                    kept.centre, kept.sense)
    print("pairs of marks with the right number of windings between them "
          "(mean error)")
    for low, high in RINGS:
        ring = rows[(rows[:, 2] >= low) & (rows[:, 2] < high)]
        for k, name in (3, "fit"), (4, "kit"):
            print(f"windings {low} to {high}, {name}:", end="")
            for near, far in SPANS:
                off = ring[(ring[:, 1] >= near) & (ring[:, 1] <= far), k]
                if len(off) < 6:
                    continue
                print(f"  {near}-{far}: {(off == 0).mean():.1%} "
                      f"({off.mean():+.2f}) of {len(off)}", end="")
                out["lines"].setdefault(f"{low}-{high}", {}).setdefault(
                    name, {})[f"{near}-{far}"] = [
                        len(off), float((off == 0).mean()), float(off.mean())]
            print()

    # Of every line the two marks that are furthest apart, by where the line
    # begins.
    rows = rows[np.lexsort((-rows[:, 1], rows[:, 0]))]
    rows = rows[np.unique(rows[:, 0], return_index=True)[1]]
    print("whole lines: windings by the count of people, of the fit and of "
          "the kit, and lines on which the last two are right")
    for low, high in RINGS:
        ring = rows[(rows[:, 2] >= low) & (rows[:, 2] < high)]
        people, by_fit, by_kit = (int(v) for v in (
            ring[:, 1].sum(), ring[:, [1, 3]].sum(), ring[:, [1, 4]].sum()))
        right = [float(v) for v in (ring[:, 3:] == 0).mean(0)]
        print(f"  from winding {low} to {high}: {len(ring)} lines, {people}, "
              f"{by_fit}, {by_kit}; {right[0]:.0%}, {right[1]:.0%}")
        out["whole_lines"][f"{low}-{high}"] = [
            len(ring), people, by_fit, by_kit, *right]

    layer, winding, away, by_fit, number, further, passed = pieces(
        fit, kept).T
    on = away < NEAR
    print(f"{on.mean():.1%} of {len(on)} pieces lie on the sheet of the fit")

    one, two = further_on(further, FURTHER / VOXEL)
    both = on[one] & on[two]
    one, two = one[both], two[both]
    # What the angle alone adds to the numbers from the first row to each.
    by_angle = np.r_[0, np.cumsum(passed)[:-1]]
    print(f"places {FURTHER} mm apart along a strand, and the share of them "
          "that are more than one winding apart by the fit and by the kit")
    for low, high in RINGS:
        here = (winding[one] >= low) & (winding[one] < high)
        i, j = one[here], two[here]
        turned = by_angle[j] - by_angle[i]
        share = [float((abs(v[j] - v[i] - turned) > 1).mean())
                 for v in (by_fit, number)]
        print(f"  windings {low} to {high}: {len(i)}, {share[0]:.1%}, "
              f"{share[1]:.1%}")
        out["along"][f"{low}-{high}"] = [len(i), *share]

    layer, winding, off = layer[on], winding[on], (number - by_fit)[on]
    values, count = np.unique(off[winding < 30], return_counts=True)
    off -= values[count.argmax()]
    print("windings by which most pieces differ from the fit, and the share "
          "of these, by layers and by windings of the fit")
    tens = range(10, 130, 10)
    print("layers  " + "".join(f"{t:>9d}-" for t in tens))
    for low in (None, *range(0, len(kept), 6)):
        here = slice(None) if low is None else \
            (layer >= low) & (layer < low + 6)
        row = []
        for ten in tens:
            some = off[here][(winding[here] >= ten)
                             & (winding[here] < ten + 10)]
            if len(some) < 100:
                row.append(None)
                continue
            values, count = np.unique(some, return_counts=True)
            row.append([int(values[count.argmax()]),
                        float(count.max() / len(some)),
                        float((some == 0).mean())])
        name = "all" if low is None else f"{low + 1}-{low + 6}"
        out["layers"][name] = row
        print(f"{name:8s}" + "".join(
            " " * 10 if r is None else f"{r[0]:+5d}:{r[1]:4.0%}" for r in row))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
