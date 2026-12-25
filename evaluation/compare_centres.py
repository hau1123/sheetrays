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


def drawn_lines(scroll, scan, folder):
    """Name and line, in the voxels of the scan, of all that people drew."""

    def moved(file, number):
        way = Frame.scaled(1)
        if number != scan:
            way = bucket.registration(scroll, number, scan)
        return Umbilicus(file).moved(way)

    published = bucket.umbilici_of(scroll)
    if published:
        yield "published", moved(published[-1], bucket.number(published[-1]))
    own = folder and folder / f"{scroll}_umbilicus.json"
    if own and own.exists():
        volume = json.loads(own.read_text())["metadata"]["source_volume"]
        yield "Drobkov", moved(str(own), bucket.number(volume))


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
    villa = json.loads((HERE / "cache" / "villa_umbilici" / f"{scroll}.json")
                       .read_text())
    lines |= {f"villa_{name}": Umbilicus.along(line)
              for name, line in villa.items()}
    drawn = dict(drawn_lines(scroll, about["scan"], folder))
    if len(drawn) > 1:
        lines["Drobkov"] = drawn["Drobkov"]
    lines, drawn = ({name: line.moved(down) for name, line in some.items()}
                    for some in (lines, drawn))
    heights = lines["sheetrays"].line[:, 0]

    def at(z):
        """Distance and sheets from each drawn line to all others."""
        places = {name: line(z) for name, line in (lines | drawn).items()}
        there = np.array(list(places.values()))
        low = np.maximum(there.min(0).astype(int) - 2, 0)
        high = np.minimum(there.max(0).astype(int) + 3, volume.shape[1:])
        plane = volume.read((int(z), *low), (int(z) + 1, *high))[0] > 0
        return {truth: {name: (
            np.hypot(*(places[name] - places[truth])),
            crossed(plane, places[name] - low, places[truth] - low))
            for name in lines if name != truth}
            for truth, line in drawn.items()
            if line.line[0, 0] <= z <= line.line[-1, 0]}

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(at, heights))
    pixel = about["voxel_size_um"] * 2 ** level / 1000
    out = {}
    for truth in drawn:
        there = [row[truth] for row in rows if truth in row]
        out[truth] = {"heights": len(there)} | {name: {
            "mm": [round(float(row[name][0] * pixel), 2) for row in there],
            "sheets": [row[name][1] for row in there]} for name in there[0]}
    return out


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
        for truth, lines in one.items():
            for name, line in lines.items():
                if name != "heights":
                    print(f"{scroll:11} {truth:9} {name:20}", told(line),
                          flush=True)
    if a.out:
        a.out.write_text(json.dumps(results) + "\n")
