"""The published full fit of PHerc. Paris 4 and the strands of a kit over the
same piece of the scan, side by side.

    python evaluation/figure_fit.py KIT Z Y X --out fit.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from figures import COLOURS, FONT, caption, grey, sheet_of
from paris4_fit import Fit
from sheetrays import numbering
from sheetrays.volume import Volume


def of_fit(fit, height):
    """The sheet of the fit at a height, as lines with one winding each."""
    places, winding = fit.across(height)
    order = np.argsort(winding, kind="stable")
    places, winding = places[order], winding[order]
    far = np.hypot(*np.diff(places, axis=0).T) > 60
    cut = np.flatnonzero(far | (np.diff(np.floor(winding)) != 0)) + 1
    return [(line, int(w[0])) for line, w in zip(
        np.split(places, cut), np.split(winding, cut)) if len(line) > 1]


def of_kit(folder, height):
    """The strands of a kit in the plane across that is nearest to a height,
    as lines with one winding each, and the height of that plane."""
    points, offset, winding = numbering.load(folder / "strands.npz")
    first, last = points[offset[:-1]], points[offset[1:] - 1]
    level = np.flatnonzero(first[:, 0] == last[:, 0])
    heights = np.unique(first[level, 0])
    height = heights[abs(heights - height).argmin()]
    here = level[first[level, 0] == height]
    return [(points[offset[k]:offset[k + 1], 1:].astype(float),
             int(winding[k])) for k in here], float(height)


def panel(image, lines, corner, zoom, width, plain=None):
    """The lines drawn over a copy of the image, with their windings."""
    image = image.copy()
    pen = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 19)
    size = image.width
    taken, notes = [], []
    drawn = []
    for line, winding in lines:
        at = (line - corner + 0.5) * zoom
        inside = ((at >= 0) & (at < size)).all(1)
        if inside.any():
            drawn.append((inside.sum(), winding, at, inside))
            pen.line([tuple(p[::-1]) for p in at], width=width, joint="curve",
                     fill=plain or COLOURS[winding % len(COLOURS)])
    # The longest lines are labelled first, wherever there is room.
    for _, winding, at, inside in sorted(drawn, key=lambda d: -d[0]):
        good = at[inside & (at > 24).all(1) & (at < size - 24).all(1)]
        for part in 0.5, 0.25, 0.75:
            if len(good) == 0:
                break
            y, x = good[int(part * (len(good) - 1))]
            if any(abs(y - b) < 23 and abs(x - a) < 34 for b, a in taken):
                continue
            taken.append((y, x))
            notes.append((x, y, str(winding)))
            break
    for x, y, text in notes:
        pen.text((x, y), text, font=font, fill=(255, 255, 255), anchor="mm",
                 stroke_width=4, stroke_fill=(0, 0, 0))
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("place", type=float, nargs=3, metavar="ZYX")
    parser.add_argument("--side", type=int, default=300,
                        help="of the piece of the scan, in voxels")
    parser.add_argument("--zoom", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    facts = json.loads((a.kit / "facts.json").read_text())
    strands, height = of_kit(a.kit, a.place[0])
    corner = np.rint(np.array(a.place[1:]) - a.side / 2).astype(int)
    scan = grey(Volume(facts["fitted_volume"]).read(
        np.r_[int(height), corner],
        np.r_[int(height) + 1, corner + a.side])[0], a.zoom)
    centre = numbering.Kept(a.kit / "layers").centre
    images = (panel(scan, of_fit(Fit(centre), height), corner, a.zoom, 3,
                    (255, 80, 255)),
              panel(scan, strands, corner, a.zoom, 5))
    caption(images[0], "published full fit")
    caption(images[1], "sheetrays")
    sheet_of(images, 2, 8).save(a.out, quality=90)
    print(f"height {height:.0f}, corner {corner}")


if __name__ == "__main__":
    main()
