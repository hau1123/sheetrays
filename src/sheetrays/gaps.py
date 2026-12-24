"""Look into the gaps between strands that lie side by side.

Outward of a strand the next one is one winding on, unless a sheet between
them is missing from the surfaces, as happens where a scroll is pressed
together and its sheets touch. The scan can tell. Between the surfaces of two
neighbouring windings lies as much papyrus as one sheet has, whether there is
air beside it or not. Where there is much more, a sheet was missed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .volume import Volume

#: Places on a piece of a strand from which the gap is looked into.
PLACES = 6
#: The direction of a strand is taken over so many pixels to both sides.
HALF = 8
#: How far outward the next strand is looked for, in voxels.
FAR = 70
#: Not where a strand runs almost straight away from the umbilicus: at least
#: this cosine between the way out and the normal of the strand.
STEEP = 0.35
#: What lies in a gap is averaged over so many places to both sides.
ALIKE = 4
#: Two strands that go on side by side over so many places are neighbouring
#: windings almost without exception. What lies between them is the measure for
#: all others, in each layer and in so many rings with as many gaps, as scans
#: are brighter in some parts than in others.
LONG, RINGS = 80, 12
#: Rings go by themselves as far as they have more places of that kind.
FEW = 1000
#: The scan is read this many levels coarser than the surfaces, and so many of
#: its planes at a time.
COARSER, THICK = 2, 64


@njit(cache=True, parallel=True)
def _next(drawn, points, begin, end, at, y0, x0):
    """The pixel of a strand that is met first on the way out from each of the
    pixels ``at``, along the normal of its strand; -1 for none. A strand has
    the pixels from ``begin`` to ``end``."""
    height, width = drawn.shape
    out = np.full(len(at), -1, np.int64)
    for n in prange(len(at)):
        k = at[n]
        a, b = max(k - HALF, begin[n]), min(k + HALF, end[n] - 1)
        ty, tx = points[b, 1] - points[a, 1], points[b, 2] - points[a, 2]
        y, x = points[k, 1], points[k, 2]
        oy, ox = y - y0, x - x0
        size = np.hypot(ty, tx)
        away = tx * oy - ty * ox               # along the normal (tx, -ty)
        if size < HALF or abs(away) < STEEP * size * np.hypot(oy, ox):
            continue
        dy, dx = np.sign(away) * tx / size, -np.sign(away) * ty / size
        for half in range(6, 2 * FAR + 1):
            i = int(np.rint(y + half / 2 * dy))
            j = int(np.rint(x + half / 2 * dx))
            if not (1 <= i < height - 1 and 1 <= j < width - 1):
                break
            met = -1
            # The way may pass between two pixels that touch at a corner.
            for u, v in ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)):
                if met < 0 and drawn[i + u, j + v] > 0:
                    met = drawn[i + u, j + v] - 1
            # The strand itself, close by, is not what is looked for.
            own = begin[n] <= met < end[n] and abs(met - k) < half + HALF
            if met >= 0 and not own:
                out[n] = met
                break
    return out


def neighbours(layer, centre):
    """Pixels of the strands in the planes across, PLACES on every piece, and
    for each the pixel that is met next on the way out."""
    points = layer.strands.points.astype(np.int64)
    offset = layer.strands.offset
    strand = np.repeat(np.arange(len(offset) - 1), np.diff(offset))
    size = np.diff(layer.first)
    places = np.unique([layer.first[:-1] + size * (2 * k + 1) // (2 * PLACES)
                        for k in range(PLACES)]) if len(layer) else []
    places = np.asarray(places, int)
    places = places[layer.axis[places] == 0]
    inner, outer = [np.empty(0, int)], [np.empty(0, int)]
    drawn = np.zeros(points[:, 1:].max(0, initial=0) + 2, np.int32)
    for height, pixels in zip(layer.heights, layer.across):
        spot = tuple(points[pixels, 1:].T)
        drawn[spot] = pixels + 1
        here = places[points[places, 0] == height]
        k = strand[here]
        met = _next(drawn, points, offset[k], offset[k + 1], here,
                    *centre(float(height)))
        inner.append(here[met >= 0])
        outer.append(met[met >= 0])
        drawn[spot] = 0
    inner, outer = np.concatenate(inner), np.concatenate(outer)
    order = np.argsort(inner)
    return inner[order], outer[order]


@njit(cache=True, parallel=True)
def _mean(box, one, two, step):
    """Mean of a volume on the way from each place to another, in its own
    voxels, read every ``step`` of them."""
    out = np.empty(len(one), np.float32)
    last = np.array(box.shape) - 1.001
    for n in prange(len(one)):
        way = two[n] - one[n]
        count = max(int(np.ceil(np.sqrt((way * way).sum()) / step)), 2)
        total = 0.0
        for k in range(count):
            at = one[n] + (k + 0.5) / count * way
            z = min(max(at[0], 0.0), last[0])
            y = min(max(at[1], 0.0), last[1])
            x = min(max(at[2], 0.0), last[2])
            i, j, m = int(z), int(y), int(x)
            for a in range(2):
                for b in range(2):
                    for c in range(2):
                        total += ((z - i if a else 1 - z + i)
                                  * (y - j if b else 1 - y + j)
                                  * (x - m if c else 1 - x + m)
                                  * box[i + a, j + b, m + c])
        out[n] = total / count
    return out


def shades(values):
    """Grey values of air and of papyrus: the most common ones on the two
    sides of the threshold that parts them best (Otsu's)."""
    count = np.bincount(values[values > 0], minlength=256).astype(float)
    count = np.convolve(count, np.ones(5) / 5, "same")
    shade = np.arange(len(count))
    below = np.cumsum(count)
    left = np.cumsum(count * shade)
    with np.errstate(invalid="ignore", divide="ignore"):
        apart = (left[-1] * below / below[-1] - left) ** 2 / (
            below * (below[-1] - below))
    part = int(np.nanargmax(np.where(np.isfinite(apart), apart, -1)))
    return float(count[:part + 1].argmax()), float(
        part + 1 + count[part + 1:].argmax())


class Scan:
    """The scan that surfaces were predicted on, in coarser voxels, which show
    how much papyrus there is well enough."""

    def __init__(self, volume, level, known=None):
        self.volume = Volume(f"{volume}/{level + COARSER}")
        self.size = 2 ** COARSER
        if known is None:
            shape = np.array(self.volume.shape)
            planes = [self.volume.read((z, 0, 0), (z + 1, *shape[1:]))
                      for z in shape[0] * np.array([1, 2, 3]) // 4]
            known = shades(np.concatenate(planes).ravel())
        self.air, self.papyrus = known
        self._made = volume, level, known

    def __reduce__(self):
        return Scan, self._made

    def between(self, one, two):
        """How much papyrus lies on the way from each place to another: as
        many voxels as it would fill without any air. Places are in voxels of
        the surfaces."""
        if len(one) == 0:
            return np.empty(0)
        one, two = (np.clip((p + 0.5) / self.size - 0.5, 0,
                            np.array(self.volume.shape) - 1.0)
                    for p in (one, two))
        out = np.empty(len(one))
        slab = one[:, 0] // THICK
        for n in np.unique(slab):
            here = slab == n
            a, b = one[here], two[here]
            low = np.floor(np.minimum(a, b).min(0)).astype(int)
            high = np.floor(np.maximum(a, b).max(0)).astype(int) + 2
            box = self.volume.read(low, high)
            out[here] = _mean(box, a - low, b - low, 1 / self.size)
        solid = (out - self.air) / (self.papyrus - self.air)
        return np.maximum(solid, 0) * np.linalg.norm(two - one, axis=1) \
            * self.size


@dataclass
class Gaps:
    """Places where one strand is seen from another on the way out."""
    inner: np.ndarray     # pixel of the strand that is looked from
    outer: np.ndarray     # pixel of the one that is met
    papyrus: np.ndarray   # what lies between, in that of one winding there
    on: np.ndarray        # places over which the two go on side by side
    winding: float        # papyrus of one winding in the layer, in voxels


def gaps(layer, centre, scan=None):
    """The gaps between the strands of a layer. Without a scan the width of a
    gap stands for the papyrus in it."""
    inner, outer = neighbours(layer, centre)
    points = layer.strands.points.astype(float)
    one, two = points[inner], points[outer]
    lies = scan.between(one, two) if scan else np.linalg.norm(two - one,
                                                              axis=1)
    if len(inner) == 0:
        return Gaps(inner, outer, lies, inner, np.nan)
    offset = layer.strands.offset
    strand = np.repeat(np.arange(len(offset) - 1), np.diff(offset))
    parts = np.r_[0, np.cumsum((np.diff(strand[inner]) != 0)
                               | (np.diff(strand[outer]) != 0))]
    on = np.bincount(parts)[parts]
    # The mean over ALIKE places to both sides in the same gap.
    k = np.arange(len(lies))
    a = np.maximum(k - ALIKE, np.searchsorted(parts, parts))
    b = np.minimum(k + ALIKE + 1, np.searchsorted(parts, parts, side="right"))
    total = np.r_[0, np.cumsum(lies)]
    lies = (total[b] - total[a]) / (b - a)

    long = on >= min(LONG, np.percentile(on, 90))
    winding = max(np.median(lies[long]), 1e-9)
    papyrus = np.empty(len(lies))
    radius = np.linalg.norm(one[:, 1:] - centre(one[:, 0]), axis=1)
    for ring in np.array_split(np.argsort(radius), RINGS):
        some = lies[ring][long[ring]]
        usual = max(np.median(some), 1e-9) if len(some) else winding
        share = len(some) / (len(some) + FEW)
        papyrus[ring] = lies[ring] / (usual ** share * winding ** (1 - share))
    return Gaps(inner, outer, papyrus, on, winding)
