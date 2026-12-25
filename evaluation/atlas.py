"""Does all of a sheet get one number? Kits against the patches of ATLAS-15k.

    python atlas.py KIT... [--out FILE]

ATLAS-15k (Samir Lerognon, 2026) is a set of 14,678 pieces of single sheets,
some 4 mm wide, that were traced in the scans of 28 scrolls. Nobody says on
which winding a piece is, but all of it is on one. For most scrolls there is
nothing else to hold the numbers against.

Only the patches of the scrolls that are asked for are fetched, some 0.5 GB
for every 800 of them, and every fourth node of each is kept.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow
import pyarrow.parquet

from paris4_data import CACHE
from paris4_whole import one_winding, report, unwrapped
from places import numbers_at
from sheetrays import numbering

FILES = ["https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/"
         "fabd0c5496d5584a5f4c5783ee60d471198e182f/data/"
         f"train-{k:05d}-of-00018.parquet" for k in range(18)]
#: Of the nodes of a patch, two voxels apart, every so many are kept.
EVERY = 4
#: So many places on each patch are looked up.
PLACES = 12


def ask(url, **request):
    """The reply to a request; a host that says it is asked too often is
    given time."""
    for wait in (2, 10, 60, 300, None):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(url, **request), timeout=60)
        except urllib.error.HTTPError as error:
            if error.code != 429 or wait is None:
                raise
        time.sleep(wait)


class Remote(io.RawIOBase):
    """A file on the web, read piece by piece."""

    def __init__(self, url):
        with ask(url, method="HEAD") as reply:
            self.size = int(reply.headers["Content-Length"])
            self.url = reply.geturl()
        self.at = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=io.SEEK_SET):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        last = min(self.at + len(buffer), self.size) - 1
        if last < self.at:
            return 0
        with ask(self.url,
                 headers={"Range": f"bytes={self.at}-{last}"}) as reply:
            found = reply.read()
        buffer[:len(found)] = found
        self.at += len(found)
        return len(found)


def patches(scroll):
    """(scan, grids): the scan in which the patches of a scroll were traced,
    and every fourth node of each, zyx in voxels of it, nan where there is
    none."""
    file = CACHE / "atlas" / f"{scroll}.npz"
    if not file.is_file():
        scan, grids = "", []
        for url in FILES:
            table = pyarrow.parquet.ParquetFile(
                pyarrow.PythonFile(Remote(url), mode="r"))
            named = table.metadata.row_group(0).column(
                table.schema_arrow.names.index("scroll")).statistics
            if not named.min <= scroll <= named.max:
                continue
            for part in table.iter_batches(
                    16, columns=["scroll", "scan", *"zyx"]):
                for k, name in enumerate(part["scroll"].to_pylist()):
                    if name == scroll:
                        scan = part["scan"][k].as_py()
                        grids.append(np.stack([_grid(part[axis][k])
                                               for axis in "zyx"], -1))
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            file, scan=scan, shape=[g.shape[:2] for g in grids],
            nodes=np.concatenate([g.reshape(-1, 3) for g in grids])
            if grids else np.empty((0, 3)))
    with np.load(file) as f:
        nodes = f["nodes"].astype(float)
        nodes[(nodes < 0).any(1)] = np.nan
        ends = np.cumsum([a * b for a, b in f["shape"]])
        return str(f["scan"]), [
            part.reshape(*shape, 3)
            for part, shape in zip(np.split(nodes, ends[:-1]), f["shape"])]


def _grid(cell):
    """Every fourth node, both ways, of a list of rows."""
    rows = cell.values
    return rows.flatten().to_numpy(zero_copy_only=False).reshape(
        len(rows), -1)[::EVERY, ::EVERY].astype(np.float32)


def check(folder):
    facts = json.loads((folder / "facts.json").read_text())
    scan, grids = patches(facts["scroll"])
    number = facts["surfaces"].rstrip("/").rsplit("/", 2)[1].split("-")[0]
    if number not in scan:
        print(f"{facts['scroll']}: no patches in scan {number}")
        return None
    kept = numbering.Kept(folder / "layers")
    random = np.random.default_rng(0)
    sets = []
    for grid in grids:
        place = grid.reshape(-1, 3)
        good = np.isfinite(place[:, 0])
        turn = np.full(len(place), np.nan)
        turn[good] = numbering.turns(place[good], kept.centre)
        turn = unwrapped(turn.reshape(grid.shape[:2])).ravel()
        good = random.permutation(np.flatnonzero(np.isfinite(turn)))[:PLACES]
        if len(good) > 3:
            sets.append((place[good], turn[good]))
    places = np.concatenate([place for place, _ in sets])
    found = numbers_at(folder / "layers", facts["surfaces"], places)
    out = report(facts["scroll"], one_winding(sets, found, kept.centre,
                                              kept.sense))
    out["patches"], out["on_a_strand"] = len(sets), float(
        np.isfinite(found).mean())
    print(f"  {len(sets)} patches; {out['on_a_strand']:.1%} of the places "
          "are on a sheet that the surfaces show")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kits", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    out = {}
    for folder in a.kits:
        found = check(folder)
        if found:
            out[folder.name] = found
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
