"""How many windings lie around every place of a cross-section.

On the way out of a scroll this number falls by one at every sheet. So where
sheets are seen, and seen which way they face, its slope is known: one over the
distance between two sheets across them, and nothing along them. Where they are
crushed, torn or missing it may be anything. The numbers that fit all of this
best, by least squares, need no centre to count from: they show where it is, as
they are highest there. Broken rims do no harm either, for only slopes are
compared, and nobody asks how many windings are left outside of the last place.

A neighbourhood whose sheets seem to face the wrong way is put right by those
around it: the numbers are found several times, and each time the slope that
was found counts as a second witness, next to the scan, for the way that the
sheets face.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
from numba import njit
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, zoom

from .faces import (CELL, COSINE, COVERED, EVERY, LEAN_2, LEAN_X, LEAN_Y,
                    PIXELS, SEEN, SINE, SPACING, SPACINGS)

#: Neighbourhoods, in cells, over which it is read how sheets run, how far they
#: are apart, and which way they face; the last also reaches a little into the
#: sections above and below, by their distance in sections.
RUN, APART, FACE, ABOVE = 1.2, 3.0, 3.0, 0.7
#: Pixels of a sheet across it, and the share of the sheets seen, in truth
#: often about 0.8, from which on a place counts in full.
THICK, FULL = 3.0, 0.55
#: Pixels that say together no more than one that stands by itself.
ALIKE = 3.0
#: Weight of a slope of nothing where nothing is known.
SOFT = 0.003
#: The scan's word on a side is not believed further than these odds (as a
#: logarithm), nor the slope that is found further than this many times a
#: sheet per distance between two.
ODDS, STEEP = 8.0, 1.5
#: Rounds on cells of twice the size, and then on the cells themselves.
ROUNDS = 4, 2


@dataclass
class Slopes:
    """What is known in every cell: a direction (up, right) across the sheets,
    how many sheets lie on the way over one cell, how sure that is (0 to 1),
    the odds that the sheets face that way (their logarithm), and the weight of
    no slope at all."""

    up: np.ndarray
    right: np.ndarray
    sheets: np.ndarray
    known: np.ndarray
    odds: np.ndarray
    soft: np.ndarray


def _smooth(cells, width):
    return gaussian_filter(cells, width, truncate=3)


def _middle(counts):
    """Middle one of the distances that were counted in classes."""
    below = np.cumsum(counts, 0)
    half = below[-1] / 2
    group = np.minimum((below < half).sum(0), len(counts) - 1)[None]
    here = np.take_along_axis(counts, group, 0) + 1e-6
    before = np.take_along_axis(below, group, 0) - here
    part = np.clip((half - before) / here, 0, 1)
    return (SPACING[group] + part * (SPACING[group + 1] - SPACING[group]))[0]


def slopes(sections, k, planes) -> Slopes:
    """Of section ``k`` among the sums over the cells (faces.py) of several,
    each summed over so many planes."""
    cells = sections[k]
    pixels = planes * CELL * CELL
    cosine, sine = (_smooth(cells[n], RUN) for n in (COSINE, SINE))
    run = np.hypot(cosine, sine) / (_smooth(cells[PIXELS] / EVERY, RUN) + 1e-3)
    angle = 0.5 * np.arctan2(sine, cosine)
    up, right = np.sin(angle), np.cos(angle)

    near = [(j, np.exp(-0.5 * ((j - k) / ABOVE) ** 2))
            for j in range(max(k - 1, 0), min(k + 2, len(sections)))]
    lean_y, lean_x, seen = (
        sum(w * _smooth(sections[j][n], FACE) for j, w in near)
        for n in (LEAN_Y, LEAN_X, SEEN))
    usual = np.sqrt(sum(s[LEAN_2].sum() for s in sections)
                    / max(sum(s[SEEN].sum() for s in sections), 1))
    lean = (lean_y * up + lean_x * right) / usual
    alone = 4 * np.pi * FACE ** 2 / ALIKE     # in a neighbourhood, per pixel
    odds = lean / (seen + 0.05) * np.sqrt(seen * alone)

    counts = np.stack([_smooth(c, APART) for c in cells[SPACINGS:]])
    apart = np.where(counts.sum(0) > 0.5, _middle(counts), 12.0)
    covered = cells[COVERED] / pixels
    share = _smooth(cells[PIXELS], APART) / THICK / pixels * apart \
        / np.maximum(_smooth(covered, APART), 0.05)
    known = (covered > 0.5) * np.clip((run - 0.3) / 0.4, 0, 1) \
        * np.clip(share / FULL, 0, 1)
    return Slopes(*(np.asarray(v, np.float32) for v in (
        up, right, CELL / apart, known, np.clip(odds, -ODDS, ODDS),
        np.where(covered > 0.5, SOFT, 0.03 * SOFT))))


def _halved(cells):
    """Means over two by two cells."""
    cells = np.pad(cells, [(0, n % 2) for n in cells.shape], mode="edge")
    return (cells[::2, ::2] + cells[1::2, ::2] + cells[::2, 1::2]
            + cells[1::2, 1::2]) / 4


def coarser(s: Slopes) -> Slopes:
    """The same, on cells of twice the size."""
    known = _halved(s.known) + 1e-6
    cosine, sine, y, x, sheets = (
        _halved(s.known * v) / known for v in (
            s.right ** 2 - s.up ** 2, 2 * s.up * s.right, s.odds * s.up,
            s.odds * s.right, s.sheets))
    size, angle = np.hypot(cosine, sine), 0.5 * np.arctan2(sine, cosine)
    up, right = np.sin(angle), np.cos(angle)
    return Slopes(up, right, np.maximum(2 * sheets, 1e-3),
                  known * np.clip((size - 0.3) / 0.5, 0, 1),
                  (y * up + x * right) / np.maximum(size, 0.3),
                  _halved(s.soft))


@njit(cache=True, nogil=True)
def _pull(value, up, right, across, along, soft, out):
    """How the weights pull at the corners of the cells: ``across`` the sheets,
    ``along`` them, and in every direction."""
    out[:] = 0
    for i in range(len(up)):
        for j in range(up.shape[1]):
            a, b = value[i, j], value[i, j + 1]
            c, d = value[i + 1, j], value[i + 1, j + 1]
            y, x = (c + d - a - b) / 2, (b + d - a - c) / 2
            u, r, s = up[i, j], right[i, j], soft[i, j] / 2
            f = across[i, j] * (u * y + r * x)
            g = along[i, j] * (u * x - r * y)
            y, x = (f * u - g * r) / 2, (f * r + g * u) / 2
            out[i, j] += s * (2 * a - b - c) - y - x
            out[i, j + 1] += s * (2 * b - a - d) - y + x
            out[i + 1, j] += s * (2 * c - a - d) + y - x
            out[i + 1, j + 1] += s * (2 * d - b - c) + y + x


@njit(cache=True, nogil=True)
def _force(up, right, weight, sheets, out):
    """What the slopes of ``sheets`` per cell, downward along (up, right), ask
    of the corners."""
    out[:] = 0
    for i in range(len(up)):
        for j in range(up.shape[1]):
            f = -weight[i, j] * sheets[i, j] / 2
            y, x = f * up[i, j], f * right[i, j]
            out[i, j] -= y + x
            out[i, j + 1] -= y - x
            out[i + 1, j] += y - x
            out[i + 1, j + 1] += y + x


@njit(cache=True, nogil=True)
def _found(value, up, right, sheets, out):
    """Slope of the numbers down along (up, right), in sheets as far apart as
    they are there."""
    for i in range(len(up)):
        for j in range(up.shape[1]):
            a, b = value[i, j], value[i, j + 1]
            c, d = value[i + 1, j], value[i + 1, j + 1]
            out[i, j] = -(up[i, j] * (c + d - a - b)
                          + right[i, j] * (b + d - a - c)) / 2 / sheets[i, j]


def _solved(s: Slopes, faces, value, enough=1e-3, rounds=150):
    """The numbers for sheets that face as they are said to (-1 to 1), by
    conjugate gradients. The numbers of an even plane, which cosines solve at
    once, lead the way."""
    across = s.known * abs(faces)
    shape = value.shape
    total = np.zeros(shape, np.float32)
    for y in (0, 1):
        for x in (0, 1):
            total[y:y + across.shape[0], x:x + across.shape[1]] += \
                (across + s.known) / 4 + s.soft
    even = np.add.outer(*(2 - 2 * np.cos(np.pi * np.arange(n) / n)
                          for n in shape)).astype(np.float32) + 1e-3
    root = 1 / np.sqrt(total)

    def nearly(left):
        waves = dctn(left * root, norm="ortho") / even
        waves[0, 0] = 0
        return idctn(waves, norm="ortho") * root

    left, pushed = (np.empty(shape, np.float32) for _ in range(2))
    _force(s.up, s.right, across * np.sign(faces), s.sheets, left)
    enough = enough * np.linalg.norm(left)
    weights = s.up, s.right, across, s.known, s.soft
    _pull(value, *weights, pushed)
    left -= pushed
    step = nearly(left)
    move, was = step, float(np.vdot(left, step))
    for _ in range(rounds):
        if np.linalg.norm(left) <= enough:
            break
        _pull(move, *weights, pushed)
        far = was / float(np.vdot(move, pushed))
        value = value + far * move
        left -= far * pushed
        step = nearly(left)
        now = float(np.vdot(left, step))
        move, was = step + now / was * move, now
    return value


def windings_around(s: Slopes) -> tuple:
    """How many windings lie around every cell, up to a number that is the same
    for all of them; and which way the sheets face, from -1 to 1, along the
    direction of the slopes."""
    small = coarser(s)
    value = np.zeros([n + 1 for n in small.up.shape], np.float32)
    seconds = np.zeros_like(small.up)
    for level, rounds in zip((small, s), ROUNDS):
        if level is s:
            value = zoom(value, 2, order=1, grid_mode=True, mode="nearest")
            value = value[:s.up.shape[0] + 1, :s.up.shape[1] + 1]
            seconds = np.empty_like(s.up)
            _found(value, s.up, s.right, s.sheets, seconds)
        for _ in range(rounds):
            faces = np.tanh(level.odds / 2 + np.clip(seconds, -STEEP, STEEP))
            value = _solved(level, faces, value)
            _found(value, level.up, level.right, level.sheets, seconds)
    return (value[1:, 1:] + value[1:, :-1] + value[:-1, 1:]
            + value[:-1, :-1]) / 4, faces
