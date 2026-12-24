"""One winding of the published full fit of PHerc. Paris 4 laid flat and
painted with the scan, as it is and after ``sheetrays settle``, and under each
picture the windings about it in a plane across the scroll.

    python figure_settle.py KIT WINDING LOW HIGH START Z Y X --out settle.jpg

LOW and HIGH are the heights of the piece laid flat, a square, START is where
it begins along the winding, and Z Y X is the middle of the piece of the plane.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import paris4_data as data
from figure_section import AROUND, Picture
from figures import caption, sheet_of
from paris4_fit import Fit
from paris4_settle import winding
from sheetrays import numbering
from sheetrays.across import settled
from sheetrays.paint import paint
from sheetrays.unroll import SPACING
from sheetrays.volume import Volume

#: Windings to both sides of the one laid flat that the plane may show.
BESIDE = 14


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("winding", type=int)
    parser.add_argument("low", type=float)
    parser.add_argument("high", type=float)
    parser.add_argument("start", type=float)
    parser.add_argument("place", type=int, nargs=3, metavar="ZYX")
    parser.add_argument("--side", type=int, default=300)
    parser.add_argument("--zoom", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    facts = json.loads((a.kit / "facts.json").read_text())
    scan, level = facts["fitted_volume"].rsplit("/", 1)
    coarse = Volume(f"{scan}/{int(level) + 1}", threads=16)
    surfaces = Volume(data.SURFACES)
    fit = Fit(numbering.Kept(a.kit / "layers").centre)
    size = a.side * a.zoom
    wholes = {k: winding(fit, k) for k in (
        a.winding - 1, a.winding, a.winding + 1)}
    whole = wholes.pop(a.winding)
    height = np.nanmean(whole[..., 0], 1)
    piece = whole[(height > a.low) & (height < a.high)]
    first = round(a.start / SPACING)
    piece = piece[:, first:first + len(piece)]
    tiles = []
    for name, grid in ("published full fit", piece), (
            "after sheetrays settle", settled(
                surfaces, piece, wholes.values())[0]):
        image = paint(coarse, grid / 2, across=SPACING / 2, depth=2,
                      pixel=len(piece) * SPACING / 2 / size, mean=True)
        low, high = np.percentile(image[image > 0], (1, 99.5))
        image = np.clip((image - low) / (high - low), 0, 1) * 255
        tiles.append(caption(Image.fromarray(image.astype(
            np.uint8)).convert("RGB").resize((size, size)),
            f"{name}, winding {a.winding}"))
    # The rows of a fit rise and fall, so take what is near the plane.
    before = {}
    for k in range(a.winding - BESIDE, a.winding + BESIDE + 1):
        grid = winding(fit, k)
        away = abs(grid - a.place)
        near = (away[..., 0] < AROUND) & (away[..., 1:] < a.side).all(-1)
        rows, columns = (np.flatnonzero(near.any(axis)) for axis in (1, 0))
        if len(rows):
            before[k] = grid[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    after = {k: settled(surfaces, grid, [
        before[j] for j in (k - 1, k + 1) if j in before])[0]
        for k, grid in before.items()}
    picture = Picture(Volume(facts["fitted_volume"]), a.place[0],
                      np.array(a.place[1:]) - a.side // 2, a.side, a.zoom)
    tiles += [picture.surfaces(before, "published full fit"),
              picture.surfaces(after, "after sheetrays settle")]
    sheet_of(tiles, 2, 8).save(a.out, quality=90)


if __name__ == "__main__":
    main()
