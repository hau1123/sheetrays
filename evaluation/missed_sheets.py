"""Measure how many windings lie between two strands: the laws of odds.py.

    python evaluation/missed_sheets.py KIT_OF_PARIS_4 KIT_OF_0139

Which winding a strand is on comes from the published full fit of PHerc.
Paris 4 (see paris4_fit.py), on its windings 10 to 80, and from the wraps that
people traced in PHerc. 0139. Prints the tables for each scroll and those with
half the weight for each, which odds.py has, and for every layer the share of
gaps that hide a sheet: as the tables foretell it, and as it is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from paris4_fit import Fit
from pherc0139_data import Traced
from sheetrays import kit, numbering, odds
from sheetrays.gaps import Scan, gaps
from sheetrays.source import Source

LAYERS = {"PHercParis4": (41, 46, 52, 58, 64, 70, 76, 82, 88),
          "PHerc0139": tuple(range(10, 43, 2))}
#: How near a strand has to be to the sheet that tells its winding.
NEAR = 4.0
#: Gaps are told apart by the number of places over which they go on.
ON = np.array([1, 4, 10, 30, 80, 200, np.inf])
#: So many gaps of each scroll, and steps, tell how papyrus grows.
SOME = 150_000


def look(kept, k, truth, scan):
    """What is seen in layer k: for every gap the true windings in it, the
    papyrus, and over how many places it goes on; and for every step of a ray
    the true windings, those counted, the support, and the papyrus."""
    layer, _ = kept.layer(k)
    rays = kit.kept(kept.folder / str(kept.names[k]))[0]
    across = np.flatnonzero(layer.axis[layer.first[:-1]] == 0)
    number = np.full(len(layer), np.nan)
    number[across] = truth.numbers(layer.middle()[across].astype(float), NEAR)

    def between(a, b):
        return number[layer.piece[b]] - number[layer.piece[a]] \
            - kept.sense * np.rint(layer.turn[b] - layer.turn[a])

    side = gaps(layer, kept.centre, scan)
    ok = layer.piece[side.inner] != layer.piece[side.outer]
    beside = np.stack([between(side.inner, side.outer), side.papyrus,
                       side.on], 1)[ok]
    one, two, on = numbering.steps(layer, rays)
    seen = np.minimum.reduceat(np.r_[rays.support, 1],
                               np.c_[one, two].ravel())[::2]
    counted = np.stack([
        between(on[one], on[two]), rays.level[two] - rays.level[one], seen,
        scan.between(rays.at(one), rays.at(two)) / side.winding], 1)
    more = counted[:, 0] - counted[:, 1]
    return (beside[(beside[:, 0] >= 0) & (beside[:, 0] <= 5)],
            counted[(counted[:, 0] >= 0) & (counted[:, 1] >= 1)
                    & (more >= -2) & (more <= 3)])


def shares(kind, value, kinds):
    """The share of the values 0 to 5, a row for each kind."""
    table = np.array([np.bincount(value[kind == k], minlength=6)
                      for k in range(kinds)]) + 0.5
    return table / table.sum(1, keepdims=True)


def of_gaps(beside):
    """Middle of the numbers of places in each class, and the table."""
    kind = np.digitize(beside[:, 2], ON) - 1
    middle = [np.log(beside[kind == k, 2]).mean() for k in range(len(ON) - 1)]
    return np.exp(middle), shares(kind, beside[:, 0].astype(int), len(ON) - 1)


def of_steps(counted):
    kind = 3 * (counted[:, 2] >= odds.WHOLE) \
        + np.clip(counted[:, 1], 1, 3) - 1
    more = counted[:, 0] - counted[:, 1] + 2
    return shares(kind, more.astype(int), 6).reshape(2, 3, 6)


def law(cases):
    """How papyrus grows with the windings k: a, b and c, so that the true k
    are as likely as can be with a + b * k in the middle and a spread of c.
    ``cases`` are lists of k, papyrus, and what is known without it."""
    def loss(p):
        total = 0
        for true, papyrus, known in cases:
            k = np.arange(known.shape[1])
            off = np.log(np.maximum(papyrus, 0.05))[:, None] \
                - np.log(np.maximum(p[0] + p[1] * k, 1e-3))
            given = known - off ** 2 / (2 * p[2] ** 2)
            total -= (given[np.arange(len(true)), true]
                      - np.logaddexp.reduce(given, 1)).mean()
        return total

    return minimize(loss, [.6, .35, .5], method="Nelder-Mead").x


def told(beside):
    """Shares of the gaps that hide a sheet: foretold, and true."""
    beside = beside[beside[:, 0] >= 1]
    likely = np.exp(odds.in_gaps(beside[:, 1], beside[:, 2]))[:, 1:]
    return (float((likely[:, 1:].sum(1) / likely.sum(1)).mean()),
            float((beside[:, 0] > 1).mean()))


def tell(name, middle, table, steps):
    print(f"{name}: shares of the gaps with 0 to 5 windings")
    for on, row in zip(middle, table):
        print(f"  over {on:5.1f} places:  "
              + "  ".join(f"{v:.4f}" for v in row))
    print("  shares of the steps with 2 windings fewer to 3 more than counted")
    for part, rows in zip(("part ", "whole"), steps):
        for n, row in enumerate(rows, 1):
            print(f"  {part} of a bundle, {n}{'+' if n == 3 else ' '} counted:"
                  "  " + "  ".join(f"{v:.4f}" for v in row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kits", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    random = np.random.default_rng(0)
    out, tables, in_gaps, on_steps = {}, [], [], []
    for folder in a.kits:
        name = json.loads((folder / "facts.json").read_text())["scroll"]
        kept = numbering.Kept(folder / "layers")
        truth = {"PHercParis4": Fit, "PHerc0139": Traced}[name](kept.centre)
        scan = Scan(*Source(name, None, None, 1.0, None).predicted_on)
        names = [str(n) for n in kept.names]
        seen = {n: look(kept, names.index(f"layer_{n:04d}.npz"), truth, scan)
                for n in LAYERS[name]}
        beside, counted = map(np.concatenate, zip(*seen.values()))
        print(f"{name}: {len(beside)} gaps and {len(counted)} steps")
        middle, table = of_gaps(beside)
        tables.append((middle, table, of_steps(counted)))
        tell(name, *tables[-1])
        some = random.permutation(beside)[:SOME]
        in_gaps.append((some[:, 0].astype(int), some[:, 1], np.log(table)[
            np.digitize(some[:, 2], ON) - 1]))
        some = random.permutation(counted)[:SOME]
        some = some[some[:, 1] <= 5]
        on_steps.append((some[:, 0].astype(int), some[:, 3],
                         odds.on_steps(some[:, 1], some[:, 2])))
        out[name] = {
            "gaps": len(beside), "steps": len(counted),
            "on": middle.tolist(), "gap_shares": table.tolist(),
            "step_shares": tables[-1][2].tolist(),
            "law_of_gaps": law(in_gaps[-1:]).tolist(),
            "law_of_steps": law(on_steps[-1:]).tolist(),
            "hidden_foretold_and_true": {
                n: told(one) for n, (one, _) in seen.items()}}
        print("  gaps that hide a sheet, foretold and true: " + ", ".join(
            f"layer {n} {p:.0%} {q:.0%}" for n, (p, q) in
            out[name]["hidden_foretold_and_true"].items()))
    middle, table, steps = zip(*tables)
    middle = np.exp(np.mean(np.log(middle), 0))
    table, steps = np.mean(table, 0), np.mean(steps, 0)
    tell("together", middle, table, steps)
    out["together"] = {"on": middle.tolist(), "gap_shares": table.tolist(),
                       "step_shares": steps.tolist(),
                       "law_of_gaps": law(in_gaps).tolist(),
                       "law_of_steps": law(on_steps).tolist()}
    for name, part in out.items():
        for what in "gaps", "steps":
            print("{}: papyrus in {} with k windings {:.2f} + {:.2f} k, "
                  "spread {:.2f}".format(name, what,
                                         *part[f"law_of_{what}"]))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
