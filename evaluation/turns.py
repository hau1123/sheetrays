"""The sense of every scroll that was tried, beside the catalogue's.

    python turns.py ../kits/* centres/* --out ../results/turns.json

A kit has its sense in ``facts.json``. For scrolls without a published
umbilicus, ``centres/`` holds centre lines placed by eye on two sections; the
sense is then read between them, as with

    sheetrays turn PHerc0841 --umbilicus centres/PHerc0841.json \\
        --z-begin 1323 --z-end 2457
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sheetrays import kit
from sheetrays.source import Source


def of_kit(folder):
    facts = json.loads((folder / "facts.json").read_text())
    rows = [(r["surface_layer"],
             float("nan") if r["sheets_per_turn"] is None
             else r["sheets_per_turn"], r["conductance"])
            for r in facts["turn_layers"]]
    return folder.name, rows, tuple(facts["catalogue"].values()), \
        "published umbilicus"


def by_eye(file):
    points = json.loads(file.read_text())["control_points"]
    source = Source(file.stem, umbilicus=str(file))
    heights = [p["z"] for p in points]
    layers = kit.layers_of(source.volume, min(heights), max(heights))
    _, rows = kit.turn(source.volume, source.centre, layers)
    return file.stem, rows, source.orientation(), "centre placed by eye"


def row(name, rows, listed, centre):
    value, conducts = kit.pooled(rows)
    seen = kit.sense_of(rows)
    known = kit.settled(None, *listed)[0]
    _, downward, left_handed, _ = kit.settled(seen, *listed)
    return {"scroll": name, "sheets_per_turn": round(value, 2),
            "conductance": round(conducts, 1), "layers": len(rows),
            "found": seen, "catalogue": known,
            "z_direction_is_top_to_bottom": downward,
            "in the catalogue": listed[0], "centre": centre}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    result = []
    for path in arguments.sources:
        found = row(*(of_kit if path.is_dir() else by_eye)(path))
        result.append(found)
        print(f"{found['scroll']:12s} {found['sheets_per_turn']:+.2f} "
              f"({found['conductance']}) {found['found']} "
              f"catalogue {found['catalogue']}", flush=True)
    if arguments.out:
        arguments.out.write_text(json.dumps(result, indent=1) + "\n")
