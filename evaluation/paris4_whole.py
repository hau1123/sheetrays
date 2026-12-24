"""The numbers of a whole kit of PHerc. Paris 4 against what people marked.

    python evaluation/paris4_whole.py KIT [--patches 600]

* lines on which the sheets were numbered one by one, relative to each other
* sheets whose winding is given outright
* places that were marked as being on one winding
* sheets traced by hand along a fibre
* pieces of a sheet that were checked by the Scroll Prize team

None of these marks is used to make the kit. The two small tables of odds.py,
though, were measured on the published fit of this scroll and on PHerc. 0139.
"""

from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from numba import njit

import paris4_data as data
from places import numbers_at
from sheetrays import numbering
from sheetrays.bucket import OPEN_DATA, listing
from sheetrays.web import load

SPANS = (1, 1), (2, 4), (5, 9), (10, 19), (20, 60)
#: Windings by which the pairs are told apart.
RINGS = (0, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, np.inf)


def marks(name):
    """(points zyx, winding or nan) of every collection of a file."""
    out = []
    for line in json.loads(data.get(name).read_text())["collections"].values():
        rows = [(*p["p"][::-1], np.nan if p.get("wind_a") is None
                 else p["wind_a"]) for p in line["points"].values()]
        if len(rows) > 1:
            rows = np.array(rows, float)
            out.append((rows[:, :3], rows[:, 3]))
    return out


@njit(cache=True)
def _unwrapped(turn):
    """Angles in turns on a grid, without jumps from cell to cell; nan where
    there is no surface or no way to the largest part."""
    height, width = turn.shape
    best = np.full(turn.shape, np.nan)
    size = 0
    seen = np.zeros(turn.shape, np.bool_)
    queue = np.empty((height * width, 2), np.int64)
    for a in range(height):
        for b in range(width):
            if seen[a, b] or np.isnan(turn[a, b]):
                continue
            out = np.full(turn.shape, np.nan)
            out[a, b] = turn[a, b]
            seen[a, b] = True
            queue[0] = a, b
            head, tail = 0, 1
            while head < tail:
                i, j = queue[head]
                head += 1
                for p, q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= p < height and 0 <= q < width \
                            and not seen[p, q] and not np.isnan(turn[p, q]):
                        step = turn[p, q] - turn[i, j]
                        out[p, q] = out[i, j] + step - np.rint(step)
                        seen[p, q] = True
                        queue[tail] = p, q
                        tail += 1
            if tail > size:
                size, best = tail, out
    return best


def patches(names, centre, most, random):
    """(points, unwrapped turns) of up to ``most`` places on each patch."""
    def one(name):
        z, y, x = (tifffile.imread(io.BytesIO(load(
            f"{OPEN_DATA}{data.DATASET}verified_patches/{name}/{k}.tif")))
            for k in "zyx")
        grid = np.stack([z, y, x], -1).astype(float)
        grid[(grid <= 0).any(-1)] = np.nan
        flat = grid.reshape(-1, 3)
        good = np.isfinite(flat[:, 0])
        turn = np.full(len(flat), np.nan)
        turn[good] = numbering.turns(flat[good], centre)
        return flat, turn.reshape(z.shape)

    with ThreadPoolExecutor(24) as pool:
        for flat, turn in pool.map(one, names):
            turn = _unwrapped(turn).ravel()
            good = np.flatnonzero(np.isfinite(turn))
            good = random.permutation(good)[:most]
            if len(good) > 3:
                yield flat[good], turn[good]


def one_winding(sets, found, sense):
    """For each set of places on one sheet: how many of them carry the number
    most of them carry, how many are on strands, how many carry that number or
    one next to it, and how many turns the sheet makes."""
    begin = np.r_[0, np.cumsum([len(p) for p, _ in sets])]
    rows = []
    for k, (points, turn) in enumerate(sets):
        # Along a sheet the number falls by the sense with every turn.
        value = found[begin[k]:begin[k + 1]] + sense * np.rint(
            turn - numbering.turns(points, CENTRE))
        value = value[np.isfinite(value)]
        if len(value) > 3:
            values, count = np.unique(value, return_counts=True)
            most = values[count.argmax()]
            rows.append((count.max(), len(value),
                         (abs(value - most) <= 1).sum(), np.ptp(turn)))
    return np.array(rows)


def report(name, rows):
    carry, on, near, turns = rows.T
    share = carry / on
    out = {"sheets": len(rows), "places": int(on.sum()),
           "share_of_places": float(carry.sum() / on.sum()),
           "share_within_one": float(near.sum() / on.sum()),
           "share_of_sheets_all": float((share == 1).mean()),
           "share_of_sheets_90_percent": float((share >= .9).mean()),
           "median_turns": float(np.median(turns))}
    print("{}: {} with {} places; {:.1%} of the places carry the number of "
          "their sheet, {:.1%} that or one next to it; all of them on {:.0%} "
          "of the sheets, 90% of them on {:.0%}; half of the sheets make "
          "{:.2f} turns or more".format(name, *out.values()))
    return out


def gather(centre, most):
    """All marks, by kind: a list of (points, windings or unwrapped turns)
    for every line, sheet or patch."""
    random = np.random.default_rng(0)
    names = [k.rstrip("/").rsplit("/", 1)[1] for k in listing(
        data.DATASET + "verified_patches/") if k.endswith("/")]
    grown = [k for k in names if k.startswith("band-seed")]
    grown = [grown[k] for k in random.permutation(len(grown))[:most]]
    made = [k for k in names if not k.startswith(("band-seed", "anon", "kb_",
                                                  "lt_", "sm_", "dj_", "et_"))]
    return {
        # Marks along a line that crosses the sheets.
        "lines": [(p, w) for p, w in marks("relative_windings.json")
                  if np.isfinite(w).all()],
        "fixed": [(p, w) for p, w in marks("abs_winding.json")
                  if np.isfinite(w).all()],
        "same": [(p, np.unwrap(numbering.turns(p, centre), period=1))
                 for p, w in marks("same_windings.json") if len(p) > 3],
        "traced": [(p[::max(len(p) // 24, 1)],
                    t[::max(len(p) // 24, 1)] + 0.5)
                   for _, p, t in data.fibres(0)],
        "made": list(patches(made, centre, 400, random)),
        "grown": list(patches(grown, centre, 12, random))}


def main():
    global CENTRE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--patches", type=int, default=600)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    kept = numbering.Kept(a.kit / "layers")
    CENTRE, sense = kept.centre, kept.sense
    out = {}
    groups = gather(CENTRE, a.patches)
    places = np.concatenate([p for g in groups.values() for p, _ in g])
    print({k: len(g) for k, g in groups.items()}, len(places), "places",
          flush=True)
    found = numbers_at(a.kit / "layers", data.SURFACES, places)
    ends = np.cumsum([sum(len(p) for p, _ in g) for g in groups.values()])
    found = dict(zip(groups, np.split(found, ends[:-1])))
    lines, fixed = groups["lines"], groups["fixed"]

    pairs = []
    at = 0
    for points, winding in lines:
        value = found["lines"][at:at + len(points)]
        at += len(points)
        turn = numbering.turns(points, CENTRE)
        i, j = np.triu_indices(len(points), 1)
        n = winding[j] - winding[i]
        off = value[j] - value[i] - sense * np.rint(turn[j] - turn[i])
        pairs.append(np.c_[abs(n), off * np.sign(n) - abs(n),
                           (value[i] + value[j]) / 2][n != 0])
    apart, wrong, near = np.concatenate(pairs).T
    known = np.isfinite(wrong)
    out["pairs"] = {}
    for inner, outer in (*RINGS, (0, np.inf)):
        ring = known & (near >= inner) & (near < outer)
        name = f"windings {inner} to {outer}" if outer < 999 else (
            f"windings {inner} on" if inner else "all")
        print(name, end=":")
        for low, high in SPANS:
            here = ring & (apart >= low) & (apart <= high)
            if here.sum() < 20:
                continue
            off = wrong[here]
            print(f" {low}-{high}: {(off == 0).mean():.1%} of {here.sum()}, "
                  f"{(abs(off) <= 1).mean():.0%} within one, "
                  f"mean {off.mean():+.2f};", end="")
            out["pairs"].setdefault(name, {})[f"{low}-{high}"] = [
                int(here.sum()), float((off == 0).mean()),
                float((abs(off) <= 1).mean()), float(off.mean())]
        print()
    print(f"{known.mean():.1%} of the pairs have both places on strands")

    winding = np.concatenate([w for _, w in fixed])
    points = np.concatenate([p for p, _ in fixed])
    off = found["fixed"] - winding
    print("given outright less numbered:", *(
        f"z {z:.0f}: " + ", ".join(
            f"{n:+.0f} x {c}" for n, c in zip(*np.unique(
                off[(abs(points[:, 0] - z) < 1) & np.isfinite(off)],
                return_counts=True)))
        for z in np.unique(np.rint(points[:, 0]))))

    for name in ("same", "traced", "made", "grown"):
        out[name] = report(name, one_winding(groups[name], found[name],
                                             sense))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
