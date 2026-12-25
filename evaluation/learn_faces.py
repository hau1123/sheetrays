"""Learn from the scan which face of a sheet is the inner one.

    python learn_faces.py [SCROLL...] --out results/faces.json

Where the centre line of a scroll is known, it is known which way is out. Here
the scan is read along lines across the sheets, from 14 pixels inside of the
surfaces to 14 pixels outside. What counts is by how much it is brighter
outside than as far inside. The weights are those that tell the two ways round
apart best on the scrolls that are learnt from. They are made blind to an even
slope of the scan, because it grows brighter towards the rim of a scroll for
other reasons. They are then tried on the other scrolls, one place at a time.
``sheetrays.faces.WEIGHTS`` holds them rounded.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from sheetrays import bucket, faces
from sheetrays.frame import Frame, Umbilicus
from sheetrays.volume import Volume

LEARN = "PHerc0139", "PHerc0332", "PHercParis4"
OTHERS = ("PHerc0125", "PHerc0211", "PHerc0358", "PHerc0800", "PHerc0813",
          "PHerc0826", "PHerc1203", "PHerc1451", "PHercMANB")
REACH = len(faces.WEIGHTS)
#: Planes of a scroll, and one in so many pixels of sheets that is looked at.
PLANES, EVERY = 6, 7
#: Sheets that run more straight to the centre than this say little about it.
ACROSS = 0.8


def centre_line(scroll, scan):
    """The published line, in the voxels of the scan."""
    file = bucket.umbilici_of(scroll)[-1]
    number, way = bucket.number(file), Frame.scaled(1)
    if number != scan:
        way = bucket.registration(scroll, number, scan)
    return Umbilicus(file).moved(way)


def profiles(scroll):
    """(n, 2 * REACH + 1) values of the scan across the sheets, from inside
    to outside."""
    surfaces, scan, level, about = bucket.coarse(scroll, faces.PIXEL)
    line = centre_line(scroll, about["scan"])
    line = line.moved(Frame.scaled(2.0 ** -level))
    surfaces, scan = Volume(surfaces, threads=16), Volume(scan, threads=16)
    shape = np.minimum(surfaces.shape, scan.shape)
    steps = np.arange(-REACH, REACH + 1)[:, None]

    def plane(z):
        box = (z, 0, 0), (z + 1, *shape[1:])
        sheet, grey = surfaces.read(*box)[0] > 0, scan.read(*box)[0]
        cosine, sine = faces.across(sheet)
        y, x = (v[::EVERY] for v in np.nonzero(sheet & (grey > 0)))
        angle = 0.5 * np.arctan2(sine[y, x], cosine[y, x])
        up, right = np.sin(angle), np.cos(angle)
        out = np.stack([y, x], 1) - line(z)
        out = (out[:, 0] * up + out[:, 1] * right) / np.hypot(*out.T)
        values = map_coordinates(grey.astype(np.float32), [
            y + steps * up * np.sign(out), x + steps * right * np.sign(out)],
            order=1).T
        return values[(abs(out) > ACROSS) & (values > 0).all(1)]

    heights = np.linspace(0.08, 0.92, PLANES) * shape[0]
    with ThreadPoolExecutor(4) as pool:
        return np.concatenate(list(pool.map(plane, heights.astype(int))))


def learnt(many):
    """The weights that tell inside from outside best, on average over the
    scrolls, from the differences of outside and inside in each."""
    middle = np.mean([d.mean(0) / np.linalg.norm(d.mean(0)) for d in many], 0)
    spread = np.mean([np.cov(d.T) / np.trace(np.cov(d.T)) for d in many], 0)
    slope = np.arange(1, REACH + 1) / np.linalg.norm(np.arange(1, REACH + 1))
    weights = np.linalg.solve(
        REACH * spread + 10 * np.outer(slope, slope) + 0.02 * np.eye(REACH),
        middle)
    return weights / abs(weights).sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scrolls", nargs="*", default=[*LEARN, *OTHERS])
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    values, differences = {}, {}
    for scroll in a.scrolls:
        values[scroll] = v = profiles(scroll)
        differences[scroll] = v[:, REACH + 1:] - v[:, REACH - 1::-1]
        print(scroll, len(v), "places", flush=True)
    results = {}
    if all(scroll in values for scroll in LEARN):
        weights = learnt([differences[scroll] for scroll in LEARN])
        results["weights"] = weights.round(3).tolist()
        print("weights", results["weights"])
    results["scrolls"] = {scroll: {
        "learnt_from": scroll in LEARN, "places": len(d),
        "share_right": round(float((d @ faces.WEIGHTS > 0).mean()), 4),
        "scan_from_inside_to_outside":
            values[scroll].mean(0).round(1).tolist()}
        for scroll, d in differences.items()}
    for scroll, one in results["scrolls"].items():
        print(scroll, f"{one['share_right']:.1%} of places right")
    if a.out:
        a.out.write_text(json.dumps(results, indent=1) + "\n")
