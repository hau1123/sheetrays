"""How often a winding map, or a finished fit, has the right number of
windings between two places that people have numbered.

    python known_windings.py marks KIT KIT/layers KIT/winding_map.npz FIT ...
    python known_windings.py wraps KIT KIT/winding_map.npz FIT ...

``marks`` are those along lines through PHerc. Paris 4, ``wraps`` the ones
that were traced one after another in PHerc. 0139. A FIT is an output folder
of villa's fitter (see villa_fit.py; this needs its environment), and
KIT/layers, which the build command leaves, stands for the numbers of the
sheets themselves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from places import numbers_at
from sheetrays import numbering
from sheetrays.frame import Umbilicus
from sheetrays.windings import WindingMap
from villa_fit import Fit, frame_of

SPANS = ((1, 1), (2, 4), (5, 9), (10, 19), (20, 99))


def marks(kit, low, high):
    """Places on one line that people numbered the windings of: the inner
    ones, the outer ones, and the windings between them."""
    import paris4_data

    lines = json.loads(paris4_data.get("relative_windings.json").read_text())
    one, two, apart = [], [], []
    for line in lines["collections"].values():
        seen = sorted((p["wind_a"], *p["p"][::-1])
                      for p in line["points"].values()
                      if p.get("wind_a") is not None
                      and low <= p["p"][2] < high)
        for i, p in enumerate(seen):
            for q in seen[i + 1:]:
                if q[0] > p[0]:
                    one.append(p[1:])
                    two.append(q[1:])
                    apart.append(q[0] - p[0])
    return np.array(one), np.array(two), np.array(apart)


def crossings(turn, radius, angles):
    """Distance from the centre at which a string passes each angle, one row
    a winding; NaN where it does not, or does so twice."""
    windings = np.arange(np.floor((turn.min() - angles[-1]) / 2 / np.pi),
                         np.ceil((turn.max() - angles[0]) / 2 / np.pi) + 1)
    at = (windings[:, None] * 2 * np.pi + angles).ravel()
    out, passes = np.full(len(at), np.nan), np.zeros(len(at), int)
    low = np.searchsorted(at, np.minimum(turn[:-1], turn[1:]))
    high = np.searchsorted(at, np.maximum(turn[:-1], turn[1:]))
    for i in np.flatnonzero(high > low):
        here = slice(low[i], high[i])
        out[here] = radius[i] + (at[here] - turn[i]) \
            / (turn[i + 1] - turn[i]) * (radius[i + 1] - radius[i])
        passes[here] += 1
    out[passes != 1] = np.nan
    return out.reshape(len(windings), -1)


def wraps(kit, low, high):
    """As :func:`marks`, from traced wraps strung together to one long sheet:
    every turn of it is one winding."""
    import pherc0139_data as traces

    angles = np.radians(np.arange(0.75, 360, 1.5))
    centre, frame = Umbilicus(kit / "umbilicus.json"), frame_of(kit)
    traced = {n: frame.points(grid) for n, grid in traces.sheets().items()}
    points = np.concatenate([grid[np.isfinite(grid[..., 0])]
                             for grid in traced.values()])
    low = max(low, int(points[:, 0].min()))
    high = min(high, int(points[:, 0].max()))
    one, two, apart = [], [], []
    for z in range(low + 10, high, max(30, (high - low) // 100)):
        middle = centre(float(z))
        for turn, radius in traces.joined(traced, z, middle):
            passed = crossings(turn, radius, angles)
            for k, angle in enumerate(angles):
                here = np.flatnonzero(np.isfinite(passed[:, k]))
                out = passed[here, k]
                if (np.diff(out) <= 0).any():
                    continue    # a wrap lies inside the one before
                at = np.c_[np.full(len(here), z), middle + out[:, None]
                           * [-np.sin(angle), np.cos(angle)]]
                i, j = np.triu_indices(len(here), 1)
                one.append(at[i])
                two.append(at[j])
                apart.append(here[j] - here[i])
    return tuple(map(np.concatenate, (one, two, apart)))


class Numbers:
    """The numbers of the sheets in a kit, at places on them."""

    def __init__(self, layers):
        self.kept = numbering.Kept(layers)
        self.surfaces = json.loads(
            (layers.parent / "facts.json").read_text())["surfaces"]
        self.back = frame_of(layers.parent).inverse()

    def between(self, one, two):
        """Windings from places out to others, the short way round; nan where
        no sheet is seen."""
        places, which = np.unique(np.concatenate([one, two]), axis=0,
                                  return_inverse=True)
        places = self.back.points(places)
        turn = numbering.turns(places, self.kept.centre)
        number = numbers_at(self.kept.folder, self.surfaces, places)
        a, b = which.reshape(2, -1)
        return number[b] - number[a] \
            - self.kept.sense * np.rint(turn[b] - turn[a])


def score(found, apart):
    known = np.isfinite(found)
    found, apart, out = found[known], apart[known], {}
    for low, high in SPANS:
        here = (apart >= low) & (apart <= high)
        if here.any():
            off = abs(found[here]) - apart[here]
            out[f"{low} to {high} apart"] = {
                "pairs": int(here.sum()),
                "right": round(float((abs(off) < 0.5).mean()), 4),
                "mean error": round(float(off.mean()), 2),
                "spread": round(float(off.std()), 2)}
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("marks", "wraps"))
    parser.add_argument("kit", type=Path)
    parser.add_argument("counted", type=Path, nargs="+", metavar="MAP_OR_FIT")
    parser.add_argument("--z", type=int, nargs=2, help="only these heights; "
                        "otherwise those of the first fit, or all")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    asked = {file.name: WindingMap.load(file) if file.suffix == ".npz"
             else Numbers(file) if (file / "numbers.npz").is_file()
             else Fit(file, a.kit) for file in a.counted}
    low, high = a.z or next((f.z for f in asked.values()
                             if isinstance(f, Fit)), (0, 1 << 30))
    one, two, apart = {"marks": marks, "wraps": wraps}[a.what](
        a.kit, low, high)
    result = {}
    for name, one_asked in asked.items():
        result[name] = score(one_asked.between(one, two), apart)
        print(name)
        for span, row in result[name].items():
            print(f"  {span:16s}{row['right']:6.1%} of {row['pairs']} right, "
                  f"error {row['mean error']:+.2f} ± {row['spread']:.2f}")
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
