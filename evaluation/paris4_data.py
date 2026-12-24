"""What people marked in PHerc. Paris 4, from the published spiral dataset.

All coordinates returned are zyx in voxels of level 2 of the 2.4 um scan
(9.6 um), the frame of the "m7" surfaces.

    python paris4_data.py FOLDER --z 8750 8950

fetches the team's own inputs of its spiral fitter for a part of the scroll:
in FOLDER/patches the checked patches that reach into it and the marks that
say what lies on one winding, or on which; and beside it, for the whole
scroll, the outer shell, the rays of the winding model and the traced fibres
(11 GB).
Left out are the lines on which people counted windings, as those are what
fits are compared with.
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from sheetrays.bucket import OPEN_DATA, listing
from sheetrays.web import load

DATASET = ("PHercParis4/representations/spiral/"
           "20260411134726-spiral-dataset-20261019084150/")
SURFACES = OPEN_DATA + (
    "PHercParis4/representations/predictions/surfaces/"
    "20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/0")
CACHE = Path(__file__).resolve().parent / "cache"


def get(key: str, folder: str = DATASET) -> Path:
    """Local copy of one object of the data set, or of another folder."""
    path = CACHE / key
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(
                OPEN_DATA + urllib.parse.quote(folder + key)) as reply, \
                part.open("wb") as file:
            shutil.copyfileobj(reply, file)
        part.replace(path)
    return path


def umbilicus() -> np.ndarray:
    points = json.loads(get("umbilicus.json").read_text())["control_points"]
    return np.array(sorted((p["z"], p["y"], p["x"]) for p in points), float)


def fibres(least_turns=1.02):
    """(number, points, turns) of every traced fibre longer than one turn;
    ``turns`` is the unwrapped angle round the umbilicus in turns."""
    names = [k[len(DATASET):] for k in listing(DATASET + "eval_fibers/")
             if k.endswith(".json")]
    with ThreadPoolExecutor(16) as pool:
        files = list(pool.map(get, names))
    centre = umbilicus()
    out = []
    for file in sorted(files):
        points = json.loads(file.read_text())["line_points"]
        xyz = np.array([p["position"] if isinstance(p, dict) else p
                        for p in points], float)
        zyx = (xyz[:, ::-1] + 0.5) / 4 - 0.5
        y = zyx[:, 1] - np.interp(zyx[:, 0], centre[:, 0], centre[:, 1])
        x = zyx[:, 2] - np.interp(zyx[:, 0], centre[:, 0], centre[:, 2])
        turns = np.unwrap(np.arctan2(y, x)) / (2 * np.pi)
        if np.ptp(turns) >= least_turns:
            out.append((int(file.stem.split("_")[-1]), zyx, turns))
    return out


def inputs(folder, first, last):
    """Fetch the team's inputs for the heights from ``first`` to ``last``."""
    names = [k for k in listing(DATASET + "verified_patches/")
             if k.endswith("/")]
    patches = folder / "patches"

    def copy(name):
        url = OPEN_DATA + urllib.parse.quote(name)
        meta = load(url + "meta.json")
        low, high = (corner[2] for corner in json.loads(meta)["bbox"])
        if low >= last or high < first:
            return 0
        place = patches / name.rstrip("/").rsplit("/", 1)[1]
        place.mkdir(parents=True, exist_ok=True)
        for axis in "xyz":
            (place / f"{axis}.tif").write_bytes(load(f"{url}{axis}.tif"))
        (place / "meta.json").write_bytes(meta)
        return 1

    with ThreadPoolExecutor(32) as pool:
        count = sum(pool.map(copy, names))
    print(f"{patches}: {count} of {len(names)} checked patches")
    for name in "abs_winding.json", "same_windings.json":
        shutil.copy(get(name), patches / name)
    shell = folder / "outer_shell"
    shell.mkdir(exist_ok=True)
    for axis in "xyz":
        shutil.copy(get(f"outer_shell/{axis}.tif"), shell)
    meta = json.loads(get("outer_shell/meta.json").read_text())
    (shell / "meta.json").write_text(json.dumps(
        meta | {"tags": ["spiral-outer-shell"]}))
    for key in listing(DATASET + "winding_inference/", ""):
        get(key[len(DATASET):])
    get("fibers.afv")
    for name in "winding_inference", "fibers.afv":
        (folder / name).unlink(missing_ok=True)
        (folder / name).symlink_to(CACHE / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--z", type=int, nargs=2, required=True)
    arguments = parser.parse_args()
    inputs(arguments.folder, *arguments.z)
