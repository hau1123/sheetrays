"""Find the centre lines of published scrolls: centres.py SCROLL[:SCAN]...

Writes umbilici/SCROLL.json and SCROLL.jpg, and keeps the sections in the cache
for the figures.
"""

import json
import pickle
import sys
import time
from pathlib import Path

from PIL import Image

from sheetrays import centre
from sheetrays.cli import save

HERE = Path(__file__).parent
CACHE = HERE / "cache" / "centres"

if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:]:
        scroll, _, scan = name.partition(":")
        begun = time.time()
        try:
            found, document = centre.of(scroll, scan=scan or None)
        except LookupError as error:
            print(scroll, error, flush=True)
            continue
        out = HERE.parent / "umbilici" / f"{scroll}.json"
        save(out, document)
        Image.fromarray(centre.picture(found.sections, found.line)).save(
            out.with_suffix(".jpg"), quality=85)
        (CACHE / f"{scroll}.pickle").write_bytes(pickle.dumps(found))
        points = document["control_points"]
        print(scroll, f"{time.time() - begun:.0f} s,", len(points), "points,",
              "scores", json.dumps([p["score"] for p in points]), flush=True)
