"""Centre lines that were found against those that people drew.

    python compare_centres.py SCROLL... --out results/centres.json
        [--drawn FOLDER/SCROLL_umbilicus.json] [--found FOLDER]

People drew the lines that are published with the scrolls, and Aleksei Drobkov
drew those of ten more scrolls (AlexeyDrobkovStrikesBack/herculaneum-umbilici
on GitHub). At the height of every section it is asked how far the line of
sheetrays lies from the drawn one, and how far the line that villa's own
estimator finds (villa_umbilicus.py). A distance alone says little: in a
flattened scroll the innermost gap is long, and all of it is as good a centre.
So the sheets are counted as well that the straight way from one to the other
crosses in the published surfaces.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from sheetrays import bucket, faces
from sheetrays.frame import Frame, Umbilicus
from sheetrays.volume import Volume

HERE = Path(__file__).parent


def drawn_line(scroll, scan, folder):
    """Who drew the centre line of a scroll, and the line in the voxels of the
    scan. Where both did, the published line is Drobkov's."""
    who, file = "published", (bucket.umbilici_of(scroll) or [None])[-1]
    if file:
        drawn_in = bucket.number(file)
    else:
        who, file = "Drobkov", str(folder / f"{scroll}_umbilicus.json")
        drawn_in = bucket.drawn_in(file)
    way = Frame.scaled(1) if drawn_in == scan \
        else bucket.registration(scroll, drawn_in, scan)
    return who, Umbilicus(file).moved(way)


def crossed(plane, one, other):
    """Sheets that lie between two places (yx) of a plane."""
    steps = np.linspace(0, 1, 2 * int(np.hypot(*(one - other))) + 2)[:, None]
    y, x = np.rint(one + steps * (other - one)).astype(int).T
    met = plane[y, x]
    return int((met[1:] & ~met[:-1]).sum())


def compared(scroll, folder, found_in):
    found = str(found_in / f"{scroll}.json")
    surfaces, _, level, about = bucket.coarse(
        scroll, faces.PIXEL, bucket.drawn_in(found))
    volume = Volume(surfaces, threads=16)
    down = Frame.scaled(2.0 ** -level)
    lines = {"sheetrays": Umbilicus(found)}
    villa = HERE / "cache" / "villa_umbilici" / f"{scroll}.json"
    if villa.exists():       # PHerc. Paris 4 has no normal grids
        lines |= {f"villa_{name}": Umbilicus.along(line)
                  for name, line in json.loads(villa.read_text()).items()}
    who, drawn = drawn_line(scroll, about["scan"], folder)
    lines, drawn = {k: v.moved(down) for k, v in lines.items()}, \
        drawn.moved(down)
    heights = lines["sheetrays"].line[:, 0]
    heights = heights[(heights >= drawn.line[0, 0])
                      & (heights <= drawn.line[-1, 0])]

    def at(z):
        """Distance and sheets from the drawn line to all others."""
        places = np.array([line(z) for line in (drawn, *lines.values())])
        low = np.maximum(places.min(0).astype(int) - 2, 0)
        high = np.minimum(places.max(0).astype(int) + 3, volume.shape[1:])
        plane = volume.read((int(z), *low), (int(z) + 1, *high))[0] > 0
        return [(np.hypot(*(place - places[0])),
                 crossed(plane, place - low, places[0] - low))
                for place in places[1:]]

    with ThreadPoolExecutor(8) as pool:
        mm, sheets = np.array(list(pool.map(at, heights))).transpose(2, 1, 0)
    mm *= about["voxel_size_um"] * 2 ** level / 1000
    return {"drawn_by": who, "heights": len(heights)} | {
        name: {"mm": mm[k].round(2).tolist(),
               "sheets": sheets[k].astype(int).tolist()}
        for k, name in enumerate(lines)}


def told(one):
    mm, sheets = np.array(one["mm"]), np.array(one["sheets"])
    return (f"{np.median(mm):6.2f} mm, {np.median(sheets):4.0f} sheets, "
            f"within 1 mm {np.mean(mm <= 1):4.0%}, "
            f"within 1/3/10 sheets {np.mean(sheets <= 1):4.0%}"
            f"{np.mean(sheets <= 3):5.0%}{np.mean(sheets <= 10):5.0%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scrolls", nargs="+")
    parser.add_argument("--drawn", type=Path, help="folder with more lines")
    parser.add_argument("--found", type=Path, default=HERE.parent / "umbilici")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    results = {}
    for scroll in a.scrolls:
        results[scroll] = one = compared(scroll, a.drawn, a.found)
        for name, line in one.items():
            if name not in ("drawn_by", "heights"):
                print(f"{scroll:11} {name:20}", told(line), flush=True)
    if a.out:
        a.out.write_text(json.dumps(results) + "\n")
