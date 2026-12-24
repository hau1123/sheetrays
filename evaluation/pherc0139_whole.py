"""The numbers of a whole kit of PHerc. 0139 against wraps that were traced
one after another.

    python evaluation/pherc0139_whole.py KIT

The wraps are strung together to one long sheet, every turn of which is one
winding (see known_windings.wraps). A kit is made without them, but for the
two small tables of odds.py, which were measured on them and on Paris 4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from known_windings import wraps
from paris4_whole import SPANS
from places import numbers_at
from sheetrays import numbering
from villa_fit import frame_of


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--pairs", type=int, default=4000, help="at most so "
                        "many of every span")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    facts = json.loads((a.kit / "facts.json").read_text())
    kept = numbering.Kept(a.kit / "layers")
    back = frame_of(a.kit).inverse()
    one, two, apart = wraps(a.kit, 0, 1 << 30)
    random = np.random.default_rng(0)
    chosen = np.concatenate([random.permutation(np.flatnonzero(
        (apart >= low) & (apart <= high)))[:a.pairs] for low, high in SPANS])
    one, two = back.points(one[chosen]), back.points(two[chosen])
    apart = apart[chosen]
    places, which = np.unique(np.concatenate([one, two]), axis=0,
                              return_inverse=True)
    print(f"{len(apart)} pairs of {len(places)} places", flush=True)
    found = numbers_at(a.kit / "layers", facts["surfaces"], places)[which]
    turn = numbering.turns(places, kept.centre)[which]
    first, second = slice(len(one)), slice(len(one), None)
    # Which of the two is further out is known.
    off = found[second] - found[first] - kept.sense * np.rint(
        turn[second] - turn[first]) - apart
    gap = np.linalg.norm(two - one, axis=1)
    out = {}
    for low, high in SPANS:
        here = (apart >= low) & (apart <= high)
        if not here.any():
            continue
        known = here & np.isfinite(off)
        out[f"{low}-{high}"] = [int(here.sum()), int(known.sum()),
                                float((off[known] == 0).mean()),
                                float((abs(off[known]) <= 1).mean())]
        print(f"{low} to {high} windings apart: {here.sum()} pairs, "
              f"{known.sum() / here.sum():.0%} on strands, of these "
              f"{(off[known] == 0).mean():.1%} right, "
              f"{(abs(off[known]) <= 1).mean():.1%} at most one off, mean "
              f"{off[known].mean():+.2f}")
    near = (apart == 1) & np.isfinite(off)
    for low, high in ((0, 8), (8, 12), (12, 20), (20, 100)):
        here = near & (gap >= low) & (gap < high)
        if here.any():
            print(f"  neighbours {low} to {high} voxels apart: "
                  f"{here.sum()}, {(off[here] == 0).mean():.1%} right")
            out[f"neighbours {low} to {high} voxels"] = [
                int(here.sum()), float((off[here] == 0).mean())]
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
