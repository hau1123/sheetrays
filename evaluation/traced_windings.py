"""Do windings that people traced get one number each, and the right steps?

    python traced_windings.py KIT... [--out FILE]

Some of the published segments are single windings, traced by hand from a
fit, and named by the winding (w058, w060, ...). All of such a sheet has to
carry one number, and two of them have to be as far apart in a kit as their
names say. Where the count begins differs from one person to the next.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from paris4_whole import unwrapped
from pherc0139_data import sheet
from places import numbers_at
from sheetrays import numbering
from sheetrays.bucket import listing

#: So many places on each winding are looked up.
PLACES = 3000


def traced(scroll, scan):
    """The grids (zyx in voxels of the scan) of the windings by number."""
    found = {}
    for segment in listing(f"{scroll}/segments/"):
        name = re.search(r"-w(\d{3})(_\d+)?/$", segment)
        for mesh in listing(segment + "mesh/") if name else ():
            if re.search(rf"-on-{scan}-[\d.]+um\.tifxyz/$", mesh):
                found[int(name[1])] = sheet(mesh)
    return dict(sorted(found.items()))


def check(folder):
    """What the places on every traced winding are numbered in a kit."""
    facts = json.loads((folder / "facts.json").read_text())
    scan = facts["fitted_volume"].rstrip("/").rsplit("/", 2)[1].split("-")[0]
    kept = numbering.Kept(folder / "layers")
    random = np.random.default_rng(0)
    sets = {}
    for name, grid in traced(facts["scroll"], scan).items():
        place = grid.reshape(-1, 3).astype(float)
        good = np.isfinite(place[:, 0])
        turn = np.full(len(place), np.nan)
        turn[good] = numbering.turns(place[good], kept.centre)
        turn = unwrapped(turn.reshape(grid.shape[:2])).ravel()
        good = random.permutation(np.flatnonzero(np.isfinite(turn)))[:PLACES]
        sets[name] = place[good], turn[good]
    if not sets:
        return None
    found = numbers_at(folder / "layers", facts["surfaces"],
                       np.concatenate([place for place, _ in sets.values()]))
    out, begin = {}, 0
    for name, (place, turn) in sets.items():
        # Along a sheet the number falls by the sense with every turn.
        value = found[begin:begin + len(place)] + kept.sense * np.rint(
            turn - numbering.turns(place, kept.centre))
        begin += len(place)
        value = value[np.isfinite(value)]
        values, count = np.unique(value, return_counts=True)
        most = values[count.argmax()]
        out[f"w{name:03d}"] = {
            "number": int(most), "places": len(value),
            "carry_it": float((value == most).mean()),
            "within_one": float((abs(value - most) <= 1).mean()),
            "turns": float(np.ptp(turn))}
        print(facts["scroll"], f"w{name:03d}", out[f"w{name:03d}"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kits", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    out = {folder.name: check(folder) for folder in a.kits}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
