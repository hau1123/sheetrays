"""The chart of what the scan shows on both sides of the sheets.

    python figure_faces.py ../results/faces.json --out ../docs/centre_faces.svg

One line for every scroll of learn_faces.py, less its own mean, and their mean.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from sheetrays.faces import PIXEL

SIZE, LEFT, RIGHT, TOP, BOTTOM = (860, 400), 78, 24, 46, 58
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MEAN, EACH = "#257de0", "#b9b9b9"
STEPS, LEVELS = range(-200, 201, 100), range(-5, 16, 5)


def drawn(profiles):
    """The chart as SVG, from (scrolls, places across the sheet) values."""
    profiles = profiles - profiles.mean(1, keepdims=True)
    away = (np.arange(profiles.shape[1]) - profiles.shape[1] // 2) * PIXEL
    low, high = min(profiles.min(), LEVELS[0]) - 1, profiles.max() + 1
    width, height = SIZE[0] - LEFT - RIGHT, SIZE[1] - TOP - BOTTOM

    def x(v):
        return LEFT + (v - away[0]) / (away[-1] - away[0]) * width

    def y(v):
        return TOP + (high - v) / (high - low) * height

    def text(at, what, anchor="middle", colour=SOFT, more=""):
        return (f'<text x="{at[0]:.1f}" y="{at[1]:.1f}" fill="{colour}" '
                f'text-anchor="{anchor}"{more}>{what}</text>')

    def line(values, colour, wide):
        points = " ".join(f"{x(a):.1f},{y(v):.1f}"
                          for a, v in zip(away, values))
        return (f'<polyline points="{points}" fill="none" stroke="{colour}" '
                f'stroke-width="{wide}" stroke-linejoin="round"/>')

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE[0]}" '
           f'height="{SIZE[1]}" viewBox="0 0 {SIZE[0]} {SIZE[1]}" '
           'font-family="system-ui, Segoe UI, Helvetica, Arial, sans-serif" '
           'font-size="14">',
           f'<rect width="{SIZE[0]}" height="{SIZE[1]}" fill="#ffffff"/>']
    for v in LEVELS:
        out += [f'<path d="M{LEFT} {y(v):.1f}H{SIZE[0] - RIGHT}" '
                f'stroke="{AXIS if v == 0 else GRID}"/>',
                text((LEFT - 10, y(v) + 5), f"{v:+d}" if v else "0", "end")]
    foot = SIZE[1] - BOTTOM
    for v in STEPS:
        out.append(text((x(v), foot + 20), f"{v:+d}" if v else "0"))
    out += [f'<path d="M{x(0):.1f} {TOP}V{foot}" stroke="{AXIS}"/>',
            text((x(0), TOP - 26), "the predicted surface", colour=INK),
            text((LEFT, TOP - 8), "inside: towards the middle of the scroll",
                 "start"),
            text((SIZE[0] - RIGHT, TOP - 8), "outside: towards the rim",
                 "end"),
            text(((LEFT + SIZE[0] - RIGHT) / 2, SIZE[1] - 12),
                 "distance across the sheet, micrometres"),
            text((0, 0), "brightness of the scan, less its mean", more=
                 f' transform="translate(18 {(TOP + foot) / 2}) rotate(-90)"')]
    out += [line(values, EACH, 1.2) for values in profiles]
    mean = profiles.mean(0)
    out.append(line(mean, MEAN, 3))
    k = int(np.argmin(abs(away - 60)))
    out += [text((x(away[k]) + 16, y(mean[k]) - 6),
                 f"mean of the {len(profiles)} scrolls", "start", INK,
                 ' font-weight="600"'), "</svg>"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    scrolls = json.loads(a.results.read_text())["scrolls"].values()
    a.out.write_text(drawn(np.array(
        [one["scan_from_inside_to_outside"] for one in scrolls])))
