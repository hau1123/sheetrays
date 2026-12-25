"""Windings of PHerc. 0139 laid flat, against the wraps that people traced.

    python pherc0139_flat.py KIT [--z 2800 7600] [--out FILE]

All windings on which the traced wraps lie are laid flat in one strip, as
``sheetrays unroll`` does it. How far, across the sheet, does the strip pass
from the places on the wraps?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

import pherc0139_data as traces
from sheetrays.across import normals, settled
from sheetrays.cli import opened
from sheetrays.flatten import evened
from sheetrays.unroll import SPACING, Unrolled
from sheetrays.volume import Volume

#: In the count of the kit the wraps w023 to w059 are between these windings.
FIRST, LAST = 20, 64
#: Sections that are laid flat at a time, and every how many places count.
SECTIONS, EVERY = 600, 7


def away(places, *surfaces):
    """How far places are from the nearest of the surfaces, across it, or
    inf."""
    nodes, facing = (np.concatenate([g.reshape(-1, 3) for g in grids])
                     for grids in (surfaces, [
                         np.nan_to_num(normals(s)) for s in surfaces]))
    good = np.isfinite(nodes).all(1)
    nodes, facing = nodes[good], facing[good]
    distance, k = cKDTree(nodes).query(places, distance_upper_bound=40)
    found = np.isfinite(distance)
    out = np.full(len(places), np.inf)
    k = k[found]
    out[found] = abs(((places[found] - nodes[k]) * facing[k]).sum(1))
    return out


def summary(off):
    return {"places": len(off), "median": float(np.median(off)),
            **{f"within {k}": float((off < k).mean()) for k in (2, 4, 6)}}


def traced():
    """Every so many of the places on the traced wraps."""
    return np.concatenate([
        grid[np.isfinite(grid[..., 0])][::EVERY].astype(float)
        for grid in traces.sheets().values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--z", type=int, nargs=2, default=(2800, 7600),
                        help="heights in voxels of the surfaces")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    surfaces = Volume(json.loads(
        (a.kit / "facts.json").read_text())["surfaces"])
    lines, windings, _, renumbered, _, _ = opened(
        SimpleNamespace(kit=a.kit, z=None))
    places = traced()
    found = {"rough": [], "settled": []}
    for begin in range(*a.z, SECTIONS):
        end = min(begin + SECTIONS, a.z[1])
        here = places[(places[:, 0] >= begin + 16) & (places[:, 0] < end - 16)]
        strip = Unrolled(lines, windings, FIRST, LAST, begin, end, renumbered)
        rough = evened(strip.points(), SPACING, strip.once)
        for name, grid in zip(found, (rough, settled(surfaces, rough)[0])):
            off = away(here, grid)
            found[name].append(off)
            print(f"z {begin} to {end}, {name}: {(off < 4).mean():.1%} of "
                  f"{len(here)} within 4 voxels", flush=True)
    out = {name: summary(np.concatenate(off)) for name, off in found.items()}
    for name, result in out.items():
        print(name, result)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
