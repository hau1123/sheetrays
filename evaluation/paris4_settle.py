"""How much of the published full fit of PHerc. Paris 4 lies on a sheet that
is seen, as it is and after ``sheetrays settle`` with the next windings.

    python paris4_settle.py KIT [--windings 20 40 60 80 100 120] [--out FILE]

On a sheet means: at most 1.5 voxels (14 um) from the middle of a published
surface.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import paris4_data as data
from paris4_fit import Fit
from sheetrays import numbering
from sheetrays.across import evenly, settled
from sheetrays.unroll import SPACING
from sheetrays.volume import Volume


def winding(fit, number):
    """One winding of the fit as a grid of places."""
    here = np.flatnonzero((fit.winding >= number)
                          & (fit.winding < number + 1))
    here = slice(here[0], here[-1] + 1)
    grid = np.stack([np.array(axis[:, here], float)
                     for axis in (fit.z, fit.y, fit.x)], -1)
    grid[(grid <= 0).any(-1)] = np.nan
    return evenly(grid, SPACING)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--windings", type=int, nargs="+",
                        default=(20, 40, 60, 80, 100, 120))
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    fit = Fit(numbering.Kept(a.kit / "layers").centre)
    surfaces = Volume(data.SURFACES)
    out = {}
    for number in a.windings:
        grid = winding(fit, number)
        moved, on, before = settled(surfaces, grid, [
            winding(fit, number + k) for k in (-1, 1)])
        here = np.isfinite(moved[..., 0])
        far = np.linalg.norm(moved - grid, axis=-1)[here]
        out[number] = {"places": int(here.sum()),
                       "on a sheet": float(before[here].mean()),
                       "after settling": float(on[here].mean()),
                       "moved by, median": float(np.median(far))}
        print(number, out[number], flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
