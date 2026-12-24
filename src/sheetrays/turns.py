"""Which way does a scroll turn? Read it off the surfaces.

A scroll is one sheet. Followed once round the umbilicus it comes back as its
own neighbour: one sheet further out if the turn went the way the scroll winds
outward, one sheet further in if it went the other way. A walk that goes round
once and ends on the very spot it left therefore has to step across the sheets
once more inward than outward, or once more outward than inward, whatever way
it takes. Which of the two it is tells the sense of the spiral.

In horizontal planes the sheets are thinned to *strands*, cut into pieces of
moderate length. Two pieces that run side by side with nothing between them
are joined by a step across; pieces that follow each other on one strand, and
the same sheet seen in two planes, are joined by a step along. No single walk
is trusted. Instead a current is driven once round the umbilicus through all
steps at once, each conducting as well as it is supported, and the steps
across are averaged over that current. An error on one way round then weighs
no more than the share of the current that takes this way. Steps across
conduct less than steps along: where sheets are pressed together some are
missing from the surfaces, and a current that wanders across there would
count too few.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from .strands import SHORTEST, strands_of

#: Sheets further apart than this many voxels are not taken for neighbours.
FARTHEST = 40
#: A step needs this many pixels of both strands to support it, and more than
#: FULL pixels do not make it any better.
SIDE_BY_SIDE = 12
FULL = 100
#: How well a step across conducts, compared with a step along.
ACROSS = 0.1
#: Strands are cut into pieces of at most this many pixels.
PIECE = 200
#: How far a sheet may move sideways from one plane to the next, in voxels.
SIDEWAYS = 4


@dataclass
class Strand:
    pixels: np.ndarray    # (n, 2) yx, in order
    outward: np.ndarray   # (n, 2) unit normals away from the umbilicus
    turns: np.ndarray     # (n,) angle round the umbilicus in turns, unwrapped


def oriented(pixels, centre, smooth=5):
    """A strand with its outward side and its angle, or None if it cannot be
    told which side faces outward."""
    n = len(pixels)
    index = np.arange(n)
    line = pixels.astype(float)
    tangent = (line[np.minimum(index + smooth, n - 1)]
               - line[np.maximum(index - smooth, 0)])
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], -1)
    radius = line - centre
    outward = (normal * radius).sum(1) / (np.linalg.norm(radius, axis=1)
                                          + 1e-9)
    if abs(outward.sum()) < 0.5 * abs(outward).sum():
        return None
    turns = np.unwrap(np.arctan2(radius[:, 0], radius[:, 1])) / (2 * np.pi)
    return Strand(pixels, normal * np.sign(outward.sum()), turns)


@njit(cache=True)
def _next_sheet(mask, owner, place, pixels, normal, own):
    """The strand met from each pixel along its normal, and the index met on
    it; -1 where there is none or another piece of sheet comes first."""
    met = np.full((len(pixels), 2), -1, np.int64)
    height, width = mask.shape
    for a in range(len(pixels)):
        left, inside = False, 0
        for r in range(1, FARTHEST + 9):
            y = int(np.rint(pixels[a, 0] + r * normal[a, 0]))
            x = int(np.rint(pixels[a, 1] + r * normal[a, 1]))
            if (y < 1 or x < 1 or y >= height - 1 or x >= width - 1
                    or (not left and r > 12)
                    or (not inside and r > FARTHEST)):
                break
            if not left:
                left = not mask[y, x]
                continue
            if not mask[y, x] and not inside:
                continue
            # Within the next sheet: its strand is a few pixels on.
            inside += 1
            if inside > 9:
                break
            for i in range(-1, 2):
                for j in range(-1, 2):
                    if owner[y + i, x + j] >= 0 and met[a, 0] < 0:
                        met[a, 0] = owner[y + i, x + j]
                        met[a, 1] = place[y + i, x + j]
            if met[a, 0] >= 0:
                if met[a, 0] == own and abs(met[a, 1] - a) < 3 * FARTHEST:
                    met[a, 0] = -1
                break
    return met


@njit(cache=True)
def _same_sheet(owner, place, pixels):
    """The strand of the next plane nearest to each pixel, and the index."""
    met = np.full((len(pixels), 2), -1, np.int64)
    height, width = owner.shape
    for a in range(len(pixels)):
        nearest = SIDEWAYS * SIDEWAYS + 1
        for i in range(-SIDEWAYS, SIDEWAYS + 1):
            for j in range(-SIDEWAYS, SIDEWAYS + 1):
                y, x = pixels[a, 0] + i, pixels[a, 1] + j
                d = i * i + j * j
                if (d < nearest and 0 <= y < height and 0 <= x < width
                        and owner[y, x] >= 0):
                    nearest = d
                    met[a, 0], met[a, 1] = owner[y, x], place[y, x]
    return met


def _tables(shape, strands):
    """Images of the number of the strand and of the index along it."""
    owner = np.full(shape, -1, np.int64)
    place = np.zeros(shape, np.int64)
    for k, s in enumerate(strands):
        owner[tuple(s.pixels.T)] = k
        place[tuple(s.pixels.T)] = np.arange(len(s.pixels))
    return owner, place


def _gather(seen, side, number, strand, others, met):
    """Add what one strand met to ``seen``: {(a, b, shift): pixels seen from a,
    from b}. ``shift`` is the angle of b less that of a, in whole turns."""
    for other in np.unique(met[met[:, 0] >= 0, 0]):
        a = np.flatnonzero(met[:, 0] == other)
        there = others[other]
        shift = np.rint(there.turns[met[a, 1]] - strand.turns[a])
        same = (there.outward[met[a, 1]] * strand.outward[a]).sum(1) > 0.3
        for w in np.unique(shift[same]):
            key = ((number, int(other), int(w)) if side == 0
                   else (int(other), number, -int(w)))
            seen.setdefault(key, [0, 0])[side] += int(
                (same & (shift == w)).sum())


def _supported(seen):
    """Steps that both strands support, with the smaller number of pixels."""
    return {k: min(n) for k, n in seen.items() if min(n) >= SIDE_BY_SIDE}


def steps_across(mask, strands):
    """Pairs (inner strand, outer strand, shift) of neighbours in a plane."""
    owner, place = _tables(mask.shape, strands)
    seen = {}
    for k, s in enumerate(strands):
        for side in (0, 1):
            met = _next_sheet(mask, owner, place, s.pixels,
                              (1 - 2 * side) * s.outward, k)
            _gather(seen, side, k, s, strands, met)
    return _supported(seen)


def steps_along(shape, lower, upper):
    """Pairs (strand, strand, shift) of one sheet in two planes."""
    seen = {}
    for side, (one, two) in enumerate(((lower, upper), (upper, lower))):
        owner, place = _tables(shape, two)
        for k, s in enumerate(one):
            _gather(seen, side, k, s, two, _same_sheet(owner, place, s.pixels))
    return _supported(seen)


def pieces_of(strand):
    """A strand cut into pieces, and the steps along from each to the next as
    (piece, piece, shift). A strand that closes on itself gets one more."""
    n = len(strand.pixels)
    count = -(-n // PIECE)
    edge = np.linspace(0, n, count + 1).astype(int)
    pieces = [Strand(strand.pixels[a:b], strand.outward[a:b],
                     strand.turns[a:b]) for a, b in zip(edge, edge[1:])]
    steps = [(k, k + 1, 0) for k in range(count - 1)]
    gap = abs(strand.pixels[-1] - strand.pixels[0]).max()
    if n > 3 * SHORTEST and gap <= 2:
        steps.append((count - 1, 0,
                      int(np.rint(strand.turns[0] - strand.turns[-1]))))
    return pieces, steps


def sheets_per_turn(first, second, shift, outward, support, count):
    """Drive a current once round the umbilicus and average the steps.

    Step e joins strand ``first[e]`` to ``second[e]``, goes ``outward[e]``
    sheets outward and has ``support[e]`` pixels. Returns how many sheets
    further out a sheet comes back per turn with rising angle atan2(y, x), and
    the conductance of the way round, which is 0 if there is no way round.
    """
    steps = len(first)
    conduct = np.minimum(support, FULL) / FULL * np.where(outward, ACROSS, 1)
    row = np.arange(steps)
    drop = coo_matrix(
        (np.r_[np.ones(steps), -np.ones(steps)],
         (np.r_[row, row], np.r_[second, first])), (steps, count)).tocsc()
    laplacian = (drop.T @ diags(conduct) @ drop
                 + diags(np.full(count, 1e-9))).tocsc()
    potential = splu(laplacian, permc_spec="MMD_AT_PLUS_A",
                     diag_pivot_thresh=0.0, options={"SymmetricMode": True}
                     ).solve(-(drop.T @ (conduct * shift)))
    current = conduct * (shift + drop @ potential)
    turns = float(current @ shift)
    if turns < 1e-3:
        return float("nan"), 0.0
    return float(current @ outward) / turns, turns


def turn_of(planes, centres):
    """:func:`sheets_per_turn` of a stack of planes of the surfaces, a few
    voxels apart. ``centres`` are the yx of the umbilicus in each."""
    rows, base, below = [], 0, []
    for mask, centre in zip(planes, centres):
        here = []
        for pixels in strands_of(mask):
            strand = oriented(pixels, centre)
            if strand is None:
                continue
            pieces, steps = pieces_of(strand)
            rows += [(base + len(here) + a, base + len(here) + b, w, 0, FULL)
                     for a, b, w in steps]
            here += pieces
        rows += [(base + a, base + b, w, 1, n)
                 for (a, b, w), n in steps_across(mask, here).items()]
        rows += [(base - len(below) + a, base + b, w, 0, n) for (a, b, w), n
                 in steps_along(mask.shape, below, here).items()]
        base += len(here)
        below = here
    if not rows:
        return float("nan"), 0.0
    first, second, shift, outward, support = np.array(rows).T
    return sheets_per_turn(first, second, shift.astype(float),
                           outward.astype(float), support.astype(float), base)
