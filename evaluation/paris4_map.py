"""The winding map and the outline in a kit of PHerc. Paris 4 against the
shell and the absolute winding numbers published for it.

    python paris4_map.py KIT --out ../results/paris4_map.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

import paris4_data as data
from sheetrays.windings import WindingMap

SHARES = (5, 25, 50, 75, 95)


def published_shell(low, high):
    """Its places (zyx) between two heights."""
    grid = np.stack([tifffile.imread(data.get(f"outer_shell/{c}.tif"))
                     for c in "zyx"], -1).astype(float)
    grid = grid[(grid > 0).all(-1)]
    return grid[(grid[:, 0] >= low) & (grid[:, 0] <= high)]


def absolute_marks(low, high):
    """(place, number of the winding) of the marks that people counted from
    the innermost winding out."""
    lines = json.loads(data.get("abs_winding.json").read_text())
    rows = np.array([(*p["p"][::-1], p["wind_a"])
                     for line in lines["collections"].values()
                     for p in line["points"].values()
                     if p.get("wind_a") is not None], float)
    rows = rows[(rows[:, 0] >= low) & (rows[:, 0] <= high)]
    return rows[:, :3], rows[:, 3]


def compare(file):
    windings = WindingMap.load(file)
    outline = np.load(file)["outline"]
    heights, centre = windings.heights, windings.centre
    shell = published_shell(heights[0], heights[-1])

    y, x = (shell[:, 1:] - centre(shell[:, 0])).T
    distance = np.hypot(y, x)
    plane = np.interp(shell[:, 0], heights, np.arange(len(heights)))
    column = np.arctan2(y, x) / (2 * np.pi) % 1 * outline.shape[1] + 0.5
    ours = map_coordinates(np.pad(outline, ((0, 0), (1, 1)), mode="wrap"),
                           [plane, column], order=1, mode="nearest")
    off = (ours - distance) / distance

    turn = 2 * np.pi * (np.arange(outline.shape[1]) + 0.5) / outline.shape[1]
    on_outline = np.concatenate([
        windings(np.c_[np.full(len(turn), z), centre(z) + radius[:, None]
                       * np.c_[np.sin(turn), np.cos(turn)]])
        for z, radius in zip(heights, outline)])
    place, number = absolute_marks(heights[0], heights[-1])
    more = number - windings(place)

    def shares(values):
        return np.percentile(values, SHARES).round(1).tolist() \
            if len(values) else []

    return {
        "heights": [heights[0], heights[-1]],
        "our outline, distance from the published shell as a share of the "
        "radius, median": round(float(np.median(abs(off))), 4),
        "places of the published shell with our outline within 3 %":
            round(float((abs(off) < 0.03).mean()), 4),
        f"windings on the published shell, {SHARES} %":
            shares(windings(shell)),
        f"windings on our outline, {SHARES} %": shares(on_outline),
        "absolute marks": len(number),
        f"their number minus the map's, {SHARES} %": shares(more)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    result = json.dumps(compare(arguments.kit / "winding_map.npz"), indent=1)
    print(result)
    if arguments.out:
        arguments.out.write_text(result + "\n")
