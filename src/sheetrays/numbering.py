"""Number the strands: which winding is every visible piece of sheet on?

Every plane of a scroll shows its sheets as strands. Cut into short pieces,
these are the nodes of a graph, which four kinds of links hold together. Two
pieces that follow each other on a strand are on one winding. So are two that
meet where a plane along the scroll crosses a plane across it. Two that a
counted ray crosses, one after the other, are as many windings apart as it
counted, if it missed none. And of two that lie side by side the outer one is a
winding further out, unless a sheet was missed there. How likely that is in
either case is told by odds.py. The numbers are those that all links together
agree on best (see solve.py and regions.py).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numba
import numpy as np
from numba import njit

from . import odds, regions, solve
from .frame import Umbilicus
from .gaps import PLACES, gaps
from .kit import kept
from .rays import Rays
from .solve import Links

#: Pixels in a piece of a strand, and every how many are kept in a kit.
PIECE, EVERY = 48, 8
#: Strands of two planes are one sheet where they pass this close to each
#: other, and a ray crosses a strand that is this close, in voxels.
MEET, NEAR = 2.6, 5.0
#: What a link between two pieces along one sheet costs that the numbers
#: contradict: about the logarithm of how many times rarer that is than a link
#: that is right.
ALONG = 8.0
#: Long rays: so many in a plane, and the windings from one crossing to the
#: next.
LONG_RAYS, LONG_STEP = 90, 5


@njit(cache=True)
def _cut(offset, turn):
    """Cut strands into pieces of about PIECE pixels, and where the angle
    passes from one turn to the next: the first pixel of every piece, and
    whether the piece goes on from the one before."""
    first = np.empty(offset[-1] + 1, np.int64)
    follows = np.empty(offset[-1] + 1, np.bool_)
    count = 0
    for k in range(len(offset) - 1):
        a = offset[k]
        while a < offset[k + 1]:
            b = a + 1
            while b < offset[k + 1] and abs(turn[b] - turn[b - 1]) < 0.5:
                b += 1
            parts = max(1, int(np.rint((b - a) / PIECE)))
            for i in range(parts):
                first[count] = a + (b - a) * i // parts
                follows[count] = first[count] > offset[k]
                count += 1
            a = b
    first[count] = offset[-1]
    return first[:count + 1], follows[:count]


@njit(cache=True)
def _nearest(drawn, places, far):
    """What is drawn nearest to each place (row, column) of an image, not
    more than ``far`` pixels away, or -1."""
    out = np.full(len(places), -1, np.int64)
    reach = int(np.ceil(far))
    height, width = drawn.shape
    for n in range(len(places)):
        y, x = places[n]
        least = far * far
        for i in range(max(int(np.rint(y)) - reach, 0),
                       min(int(np.rint(y)) + reach + 1, height)):
            for j in range(max(int(np.rint(x)) - reach, 0),
                           min(int(np.rint(x)) + reach + 1, width)):
                off = (i - y) ** 2 + (j - x) ** 2
                if drawn[i, j] > 0 and off <= least:
                    least = off
                    out[n] = drawn[i, j] - 1
    return out


def turns(points, centre):
    """Angle of places round the umbilicus, in turns from 0 to 1."""
    off = points[:, 1:] - centre(points[:, 0])
    return (np.arctan2(off[:, 0], off[:, 1]) / (2 * np.pi) + 0.5) % 1


class Kept:
    """The numbered strands of a kit, as the build command leaves them."""

    def __init__(self, folder):
        self.folder = folder
        with np.load(folder / "numbers.npz") as f:
            self.names, self.begin, self.depth = (
                f["names"], f["begin"], int(f["depth"]))
            self.reach, self.first, self.number = (
                f["reach"], f["first"], f["number"])
            self.sense = int(f["sense"])
            self.centre = Umbilicus.along(f["umbilicus"])

    def __len__(self):
        return len(self.names)

    def layer(self, n):
        """The strands of a layer and the numbers of their pieces."""
        strands = kept(self.folder / str(self.names[n]))[2]
        return (Layer(strands.inside(self.centre, self.reach[n]), self.centre),
                self.number[self.first[n]:self.first[n + 1]])


class Layer:
    """The strands of one layer cut into pieces."""

    def __init__(self, strands, centre):
        self.strands, points = strands, strands.points
        self.turn = turns(points, centre).astype(np.float32)
        self.first, self.follows = _cut(strands.offset, self.turn)
        #: Piece that each pixel belongs to.
        self.piece = np.repeat(np.arange(len(self)), np.diff(self.first))
        axis = np.repeat(strands.axis, np.diff(strands.offset))
        self.axis = axis
        self.along = np.flatnonzero(axis > 0)
        across = np.flatnonzero(axis == 0)
        across = across[np.argsort(points[across, 0], kind="stable")]
        self.heights, begin = np.unique(points[across, 0], return_index=True)
        #: Pixels of the strands in each of the planes across, at ``heights``.
        self.across = np.split(across, begin[1:])

    def __len__(self):
        return len(self.first) - 1

    def middle(self):
        """The mean place of each piece."""
        size = np.diff(self.first)
        return np.stack([np.bincount(self.piece, column) / size
                         for column in self.strands.points.T],
                        1).astype(np.float32)

    def nearest(self, points, far, within=0.5):
        """The pixel nearest to each place in the plane across that is nearest
        to it, if that is not more than ``within`` voxels off; -1 for none."""
        out = np.full(len(points), -1, np.int64)
        if len(self.heights) == 0:
            return out
        shape = self.strands.points[:, 1:].max(0) + 1
        drawn = np.zeros(shape, np.int32)
        plane = abs(points[:, :1] - self.heights).argmin(1)
        ok = abs(points[:, 0] - self.heights[plane]) <= within
        for k, pixels in enumerate(self.across):
            here = np.flatnonzero(ok & (plane == k))
            if len(here) == 0:
                continue
            spot = tuple(self.strands.points[pixels, 1:].T)
            drawn[spot] = pixels + 1
            out[here] = _nearest(drawn, points[here, 1:].astype(float), far)
            drawn[spot] = 0
        return out

    def rim(self, z):
        """The strands along the scroll where they reach height z."""
        i = self.along[self.strands.points[self.along, 0] == z]
        points = self.strands.points[i].astype(np.int64)
        axis = self.axis[i].astype(np.int64)
        fixed = np.where(axis == 1, points[:, 1], points[:, 2])
        free = np.where(axis == 1, points[:, 2], points[:, 1])
        key = ((axis * 2 ** 20 + fixed) * 2 ** 21) + free
        order = np.argsort(key)
        i = i[order]
        return Rim(key[order], self.piece[i], self.turn[i])


@dataclass
class Rim:
    """Pixels of strands along the scroll at the first or the last height of a
    layer, in an order in which neighbours in one plane follow each other."""

    key: np.ndarray
    piece: np.ndarray
    turn: np.ndarray


def _turned(one, a, two, b):
    """How many times the angle passes from one turn to the next between
    pixels a of one layer and pixels b of another."""
    return np.rint(two.turn[b] - one.turn[a])


def _along(one, a, first, two, b, second, sense):
    """Links between the pieces of pixels that lie on one sheet."""
    ends = np.stack([first + one.piece[a], second + two.piece[b]])
    _, once = np.unique(ends[0] << 32 | ends[1], return_index=True)
    return Links.of(*ends[:, once],
                    sense * _turned(one, a, two, b)[once], ALONG, ALONG)


def steps(layer, rays):
    """The steps of rays from one strand to the next that they meet: the
    crossings where they begin and end, and for all crossings of the rays the
    pixel of the strand there, or -1."""
    rise = np.median(np.diff(layer.heights)) if len(layer.heights) > 1 else 0
    ray = np.repeat(np.arange(len(rays)), np.diff(rays.offset))
    on = layer.nearest(rays.at(np.arange(len(ray))), NEAR, rise / 2)
    met = np.flatnonzero(on >= 0)
    one, two = met[:-1], met[1:]
    ok = (ray[one] == ray[two]) & (layer.piece[on[one]]
                                   != layer.piece[on[two]])
    return one[ok], two[ok], on


def links_in(layer, rays, sense, first=0, weigh=None):
    """Links along the sheets of one layer of strands and links of counted
    rays, and the pixel under each crossing of the rays or -1. Pieces are
    numbered from ``first``. ``weigh(one, two)`` tells how much papyrus lies
    between places, in windings."""
    b = layer.first[:-1][layer.follows]
    points = layer.strands.points
    v = layer.along[np.isin(points[layer.along, 0], layer.heights)]
    met = layer.nearest(points[v], MEET)
    along = [_along(layer, a, first, layer, b, first, sense)
             for a, b in ((b - 1, b), (met[met >= 0], v[met >= 0]))]

    one, two, on = steps(layer, rays)
    # Where a crossing between the two lies on no strand, the weaker step.
    seen = np.minimum.reduceat(np.r_[rays.support, 1], np.c_[one, two].ravel()
                               )[::2] if len(one) else np.empty(0)
    windings, *costs = odds.asked(odds.on_steps(
        rays.level[two] - rays.level[one], seen,
        weigh and weigh(rays.at(one), rays.at(two))))
    one, two = on[one], on[two]
    counted = Links.of(
        first + layer.piece[one], first + layer.piece[two],
        windings + sense * _turned(layer, one, layer, two), *costs)
    return Links.concatenate(along), counted, on


def links_beside(layer, side, sense, first=0, law=odds.IN_GAPS):
    """Links between pieces of strands that lie side by side, from the gaps
    between them."""
    a, b = side.inner, side.outer
    ok = layer.piece[a] != layer.piece[b]
    a, b = a[ok], b[ok]
    turned = (sense * _turned(layer, a, layer, b)).astype(np.int64)
    one, two = layer.piece[a], layer.piece[b]
    # Every piece looks out from PLACES pixels; what they see counts once.
    _, once, same = np.unique(one << 34 | two << 4 | (turned + 5),
                              return_index=True, return_inverse=True)
    likely = odds.in_gaps(side.papyrus[ok], side.on[ok], law) / PLACES
    windings, *costs = odds.asked(np.stack(
        [np.bincount(same, column, len(once)) for column in likely.T], 1))
    return Links.of(first + one[once], first + two[once],
                    windings + turned[once], *costs)


def links_between(lower, upper, first, second, sense, far=2):
    """Links where strands along the scroll go on from one layer to the next,
    from the :class:`Rim` of one to that of the other."""
    count = len(upper.key)
    if len(lower.key) == 0 or count == 0:
        return Links.of(*np.zeros((5, 0)))
    k = np.clip(np.searchsorted(upper.key, lower.key), 1, max(count - 1, 1))
    k = np.minimum(k, count - 1)
    k -= (k > 0) & (abs(lower.key - upper.key[k - 1])
                    < abs(lower.key - upper.key[k]))
    ok = np.flatnonzero(abs(lower.key - upper.key[k]) <= far)
    return _along(lower, ok, first, upper, k[ok], second, sense)


def numbers(inside, between, first, start, workers=1):
    """The number of every piece, and the shares of the links of each kind
    that agree with them. ``inside`` holds, for every layer, the links along
    its sheets, the counted ones, and those between neighbours; ``between``
    those from each layer to the next; ``first`` the first piece of each
    layer; ``start`` numbers to start from. Both lists are emptied, as it
    takes gigabytes to hold all links of a large scroll twice."""
    turns = inside, [(p,) for p in between[::2]], [
        (p,) for p in between[1::2]]
    parts = [part for turn in turns for part in turn]
    links = Links.concatenate([p for part in parts for p in part])
    kind = np.repeat([k for part in parts for k in range(len(part))],
                     [len(p) for part in parts for p in part])
    block = np.cumsum([0] + [sum(map(len, part)) for part in parts])
    turn = np.cumsum([0] + [len(t) for t in turns])
    parts = [links.part(a, b) for a, b in zip(block, block[1:])]
    within, *others = (parts[a:b] for a, b in zip(turn, turn[1:]))
    beyond = [others[k % 2][k // 2] for k in range(len(between))]
    del turns
    inside.clear()
    between.clear()
    number = solve.pulled(links, block, turn, start)
    number = regions.moved(links, within, beyond, first, number, workers)
    agree = number[links.two] - number[links.one] == links.windings
    return number, tuple(float(agree[kind == k].mean()) for k in range(3))


@dataclass
class Numbered:
    """The strands of a scroll, layer by layer, and which winding each piece
    of them is on."""

    first: np.ndarray      # number of the first piece of each layer
    middle: np.ndarray     # (n, 3) mean place of the pieces
    number: np.ndarray     # (n,) their winding
    piece: list            # by layer, the piece under each crossing or -1
    turn: list             # and the angle there, in turns
    held: tuple            # shares of the links along sheets, of the counted
                           # ones, and of those between neighbours that agree

    def of(self, k):
        """Numbers of the pieces of layer k."""
        return self.number[self.first[k]:self.first[k + 1]]


def _look(job):
    """What one layer tells, in a process of its own, with its pieces numbered
    from 0."""
    file, reach, begin, depth, centre, sense, scan = job
    rays, _, strands = kept(file)
    layer = Layer(strands.inside(centre, reach), centre)
    side = gaps(layer, centre, scan)
    *links, on = links_in(
        layer, rays, sense, 0, scan and (
            lambda one, two: scan.between(one, two) / side.winding))
    links.append(links_beside(layer, side, sense, 0,
                              odds.IN_GAPS if scan else odds.WIDTH))
    return (links, layer.middle(), np.where(on < 0, -1, layer.piece[on]),
            layer.turn[on], layer.rim(begin), layer.rim(begin + depth - 1))


def number_strands(files, reach, begin, depth, centre, sense, guess,
                   scan=None, workers=None):
    """Number the pieces of all strands of a scroll.

    ``files`` hold what was found in its layers, from the lowest up: they
    begin at the heights ``begin`` and are ``depth`` voxels high. Strands
    count as far as ``reach`` (layers, angles) from the umbilicus.
    ``guess(places)`` tells roughly how many windings there are from there to
    a place, and the ``scan`` how much papyrus lies between neighbours.
    """
    first, inside, between = [0], [], []
    middle, pieces, turned = [], [], []
    upper = None
    jobs = [(file, r, z, depth, centre, sense, scan)
            for file, r, z in zip(files, reach, begin)]
    workers = min(workers or os.cpu_count() or 1, 8, len(jobs))
    with ProcessPoolExecutor(workers, get_context("spawn"),
                             numba.set_num_threads, (1,)) as pool:
        for n, (links, middles, on, turn, low, high) in enumerate(
                pool.map(_look, jobs)):
            for part in links:
                part.one += first[-1]
                part.two += first[-1]
            inside.append(links)
            if n and begin[n - 1] + depth == begin[n]:
                between.append(links_between(upper, low, *first[-2:], sense))
            elif n:
                between.append(Links.of(*np.zeros((5, 0))))
            middle.append(middles)
            pieces.append(np.where(on < 0, -1, first[-1] + on))
            turned.append(turn)
            first.append(first[-1] + len(middles))
            upper = high
    middle = np.concatenate(middle)
    print(f"numbering {len(middle)} pieces of strands", flush=True)
    first = np.array(first)
    number, held = numbers(inside, between, first, guess(middle), workers)
    return Numbered(first, middle, number, pieces, turned, held)


@njit(cache=True)
def _beside(drawn, places, outward, far):
    """What is drawn next to each place inward and outward, and how far off:
    (n, 2) indices, -1 where there is nothing, and (n, 2) distances."""
    height, width = drawn.shape
    out = np.full((len(places), 2), -1, np.int64)
    away = np.full((len(places), 2), np.nan)
    for n in range(len(places)):
        for side in range(2):
            for half in range(2 * far + 1):
                r = half / 2 * (2 * side - 1)
                y = int(np.rint(places[n, 0] + r * outward[n, 0]))
                x = int(np.rint(places[n, 1] + r * outward[n, 1]))
                if not (1 <= y < height - 1 and 1 <= x < width - 1):
                    break
                # The line may pass between two pixels that touch at a corner.
                for i, j in ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)):
                    if drawn[y + i, x + j] > 0 and out[n, side] < 0:
                        out[n, side] = drawn[y + i, x + j] - 1
                if out[n, side] >= 0:
                    away[n, side] = abs(r)
                    break
    return out, away


def between_strands(layer, number, points, centre, sense, far=40):
    """Windings from the umbilicus to each place, read off between the two
    strands next to it in the planes below and above; nan where there are
    none. ``number`` holds the numbers of the layer's pieces."""
    points = np.asarray(points, float)
    off = points[:, 1:] - centre(points[:, 0])
    outward = off / np.maximum(np.linalg.norm(off, axis=1), 1e-9)[:, None]
    turn = turns(points, centre)
    total, weight = np.zeros(len(points)), np.zeros(len(points))
    drawn = np.zeros(layer.strands.points[:, 1:].max(0) + 2, np.int32)
    rise = np.median(np.diff(layer.heights))
    for height, pixels in zip(layer.heights, layer.across):
        here = np.flatnonzero(abs(points[:, 0] - height) < rise)
        if len(here) == 0:
            continue
        spot = tuple(layer.strands.points[pixels, 1:].T)
        drawn[spot] = pixels + 1
        met, away = _beside(drawn, points[here, 1:], outward[here], far)
        drawn[spot] = 0
        value = number[layer.piece[met]] \
            + sense * np.rint(turn[here, None] - layer.turn[met])
        value[met < 0] = np.nan
        share = away[:, 0] / np.maximum(away.sum(1), 1e-9)
        found = value[:, 0] + share * (value[:, 1] - value[:, 0])
        # Next to one strand only: on it, or nowhere.
        for side in range(2):
            alone = np.isnan(found) & (away[:, side] < NEAR)
            found[alone] = value[alone, side]
        good = np.isfinite(found)
        near = 1 - abs(points[here, 0] - height) / rise
        total[here[good]] += (near * found)[good]
        weight[here[good]] += near[good]
    with np.errstate(invalid="ignore"):
        return np.where(weight > 0, total / weight, np.nan)


@njit(cache=True)
def _levels(offset, level, value, room, against):
    """For every ray whole levels that rise from crossing to crossing and are
    as close as possible to ``value`` where that is known; a step that differs
    from the counted one costs ``against`` for every winding."""
    out = level.copy()
    wide = 2 * room + 1
    for r in range(len(offset) - 1):
        a, b = offset[r], offset[r + 1]
        known = [i for i in range(a, b) if not np.isnan(value[i])]
        if len(known) < 2:
            continue
        # Shift the counted levels to where most values are met.
        shift = np.rint(np.median(np.array(
            [value[i] - level[i] for i in known])))
        cost = np.zeros((b - a, wide))
        came = np.zeros((b - a, wide), np.int64)
        for i in range(a, b):
            for k in range(wide):
                least = 0.0
                if i > a:
                    least = np.inf
                    # From k to j the step grows by k - j over the counted.
                    for j in range(wide):
                        if level[i] - level[i - 1] + k - j < 1:
                            continue
                        c = cost[i - 1 - a, j] + against * abs(k - j)
                        if c < least:
                            least = c
                            came[i - a, k] = j
                if not np.isnan(value[i]):
                    least += min(abs(level[i] + shift + k - room - value[i]),
                                 1.0)
                cost[i - a, k] = least
        k = int(cost[-1].argmin())
        for i in range(b - 1, a - 1, -1):
            out[i] = level[i] + k - room
            k = came[i - a, k]
        out[a:b] -= out[a]
    return out


def levelled(rays, piece, turn, number, sense, *, room=4, against=0.3):
    """The rays with levels that agree with the numbers of the strands which
    they cross; ``piece`` and ``turn`` say which these are, as in
    :class:`Numbered`."""
    ray = np.repeat(np.arange(len(rays)), np.diff(rays.offset))
    known = piece >= 0
    # Angles that a ray passes, counted from that of its first crossing.
    start = np.full(len(rays), np.nan)
    k = np.flatnonzero(known)[::-1]
    start[ray[k]] = turn[k]
    value = np.full(len(piece), np.nan)
    value[known] = number[piece[known]] + sense * np.rint(
        start[ray[known]] - turn[known])
    level = _levels(rays.offset.astype(np.int64),
                    rays.level.astype(np.int64), value, room, against)
    return Rays(rays.origin, rays.step, rays.offset, rays.crossing,
                level.astype(rays.level.dtype), rays.support)


@njit(cache=True)
def _met(drawn, y0, x0, dy, dx, first):
    """What a ray in an image meets from ``first`` pixels on: indices and
    distances."""
    height, width = drawn.shape
    index = np.empty(max(height, width), np.int64)
    away = np.empty(max(height, width))
    n = 0
    half = int(2 * first)
    while n < len(index):
        half += 1
        y = int(np.rint(y0 + half / 2 * dy))
        x = int(np.rint(x0 + half / 2 * dx))
        if not (1 <= y < height - 1 and 1 <= x < width - 1):
            break
        for i, j in ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)):
            if drawn[y + i, x + j] > 0:
                index[n] = drawn[y + i, x + j] - 1
                away[n] = half / 2
                n += 1
                half += 4                      # past this strand
                break
    return index[:n], away[:n]


def long_rays(layer, number, centre, sense, *, shift=0):
    """Level rays from the umbilicus to the rim in every plane across, with a
    crossing at every fifth winding by the numbers of the strands.

    A counted ray ends after some fifteen windings. These tell a fit how many
    there are between places further apart. Their support is nan, as nothing is
    counted on them."""
    parts = []
    drawn = np.zeros(layer.strands.points[:, 1:].max(0, initial=0) + 2,
                     np.int32)
    for n, (height, pixels) in enumerate(zip(layer.heights, layer.across)):
        spot = tuple(layer.strands.points[pixels, 1:].T)
        drawn[spot] = pixels + 1
        y, x = centre(float(height))
        for k in range(LONG_RAYS):
            # The rays of one plane fall between those of the last.
            turn = (k + 0.618 * (n + shift)) % LONG_RAYS / LONG_RAYS
            step = np.array([0, *(-f(2 * np.pi * turn)
                                  for f in (np.sin, np.cos))])
            met, away = _met(drawn, y, x, step[1], step[2], 20)
            whole = number[layer.piece[met]] + sense * np.rint(
                turn - layer.turn[met]).astype(int)
            good = whole % LONG_STEP == k % LONG_STEP
            whole, away = whole[good], away[good]
            # A number met twice, or out of order, is one too many.
            good = np.ones(len(whole), bool)
            good[1:] &= whole[1:] > np.maximum.accumulate(whole)[:-1]
            good[:-1] &= whole[:-1] < np.minimum.accumulate(
                whole[::-1])[::-1][1:]
            whole, away = whole[good], away[good]
            if len(whole) > 3:
                parts.append(Rays(
                    np.array([[height, y, x]], float), step[None],
                    np.array([0, len(whole)]), away.astype(np.float32),
                    (whole - whole[0]).astype(np.int32),
                    np.full(len(whole), np.nan, np.float32)))
        drawn[spot] = 0
    return Rays.concatenate(parts)


def lines(layer, number, frame, renumbered):
    """The strands in the planes across as lines on one winding each, with
    every eighth of their pixels, in voxels of the fitted volume: (points,
    length of each line, winding). The windings are in the count of the
    fitter, to which :class:`spiral.Renumbered` leads."""
    none = np.empty((0, 3), np.int32), np.empty(0, int), np.empty(0, int)
    if len(layer) == 0:
        return none
    # A line goes on while the pieces follow each other on one winding.
    begin = np.flatnonzero(~np.r_[False, layer.follows[1:]
                                  & (number[1:] == number[:-1])])
    end = np.r_[begin[1:], len(layer)]
    across = layer.axis[layer.first[begin]] == 0
    begin, end = begin[across], end[across]
    if len(begin) == 0:
        return none
    pixels = [np.r_[a:b - 1:EVERY, b - 1]
              for a, b in zip(layer.first[begin], layer.first[end])]
    line = np.repeat(np.arange(len(pixels)), [len(p) for p in pixels])
    points = layer.strands.points[np.concatenate(pixels)]
    winding = number[begin][line] + renumbered(points)
    first = np.flatnonzero(np.r_[
        True, (np.diff(line) != 0) | (np.diff(winding) != 0)])
    return (np.rint(frame.points(points)).astype(np.int32),
            np.diff(np.r_[first, len(line)]), winding[first])


def save(file, parts):
    """Save the :func:`lines` of all layers."""
    points, length, winding = (np.concatenate(p) for p in zip(*parts))
    steps = np.diff(points, axis=0, prepend=0).T
    if abs(steps).max(initial=0) < 1 << 15:
        steps = steps.astype(np.int16)
    np.savez_compressed(file, steps_zyx=steps, winding=winding,
                        offset=np.r_[0, np.cumsum(length)])


def load(file):
    """(points zyx, offset of each line, winding of each line)."""
    with np.load(file) as f:
        return (np.cumsum(f["steps_zyx"], 1, np.int32).T, f["offset"],
                f["winding"])


class Lines:
    """The numbered strands of a kit as they are handed out: lines in planes
    across the scroll, each on one winding."""

    def __init__(self, file, frame, renumbered):
        self.points, self.offset, self.winding = load(file)
        self.back, self.renumbered = frame.inverse(), renumbered
        #: The height of each line in voxels of the surfaces.
        self.height = self.back.points(self.points[self.offset[:-1]])[:, 0]
        height = np.sort(self.height)
        step = np.diff(height)
        half = np.median(step[step > 4]) / 2 if (step > 4).any() else 1.0
        #: The heights between which there are any.
        self.begin, self.end = (int(np.rint(height[0] - half)),
                                int(np.rint(height[-1] + half)))

    def near(self, numbers, begin, end):
        """The points of all lines between two heights that have one of our
        ``numbers``, from the first to the last of them, in voxels of the
        surfaces, and the number of each."""
        line = np.flatnonzero((self.winding >= min(numbers))
                              & (self.winding <= max(numbers) + 1)
                              & (self.height > begin - 1)
                              & (self.height < end + 1))
        first, length = self.offset[line], np.diff(self.offset)[line]
        # Where each point is: one after another, but for jumps between lines.
        at = np.arange(length.sum()) + np.repeat(
            first - np.r_[0, np.cumsum(length)[:-1]], length)
        points = self.back.points(self.points[at])
        number = np.repeat(self.winding[line], length)
        here = (points[:, 0] >= begin) & (points[:, 0] < end)
        return points[here], number[here] - self.renumbered(points[here])
