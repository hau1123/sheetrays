"""How near the windings of a fit of PHerc. 0139 pass to the wraps that people
traced, as they are and after ``sheetrays settle``.

    python pherc0139_settle.py KIT RUN [--out FILE]

RUN is the folder in which villa's fit_spiral.py leaves its surfaces.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pherc0139_flat import FIRST, LAST, away, summary, traced
from sheetrays.across import evenly, settled
from sheetrays.shell import read_tifxyz
from sheetrays.unroll import SPACING
from sheetrays.volume import Volume
from sheetrays.windings import WindingMap

#: Places nearer than this to the ends of the fit do not count, in voxels.
EDGE = 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    surfaces = Volume(json.loads(
        (a.kit / "facts.json").read_text())["surfaces"])
    frame = WindingMap.load(a.kit / "winding_map.npz").frame
    fitted, = a.run.glob("*/meshes/fitted")
    grids = [frame.inverse().points(evenly(
        read_tifxyz(fitted / f"w{k:03d}"), SPACING * frame.size))
        for k in range(FIRST - 10, LAST + 10)]
    places = traced()
    places = places[
        (places[:, 0] > max(np.nanmin(g[..., 0]) for g in grids) + EDGE)
        & (places[:, 0] < min(np.nanmax(g[..., 0]) for g in grids) - EDGE)]
    moved = [settled(surfaces, grid, [
        grids[j] for j in (k - 1, k + 1) if 0 <= j < len(grids)])
        for k, grid in enumerate(grids)]
    out = {"as fitted": summary(away(places, *grids)),
           "settled": summary(away(places, *(m[0] for m in moved)))}
    for name, which in ("as fitted", 2), ("settled", 1):
        out[name]["on a sheet"] = float(np.concatenate(
            [m[which][np.isfinite(m[0][..., 0])] for m in moved]).mean())
        print(name, out[name])
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
