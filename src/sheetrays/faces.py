"""Tell in the scan which face of a sheet is the inner one.

Surfaces are predicted on the recto, the face that was written on and looks to
the middle of the scroll. The scan is not the same on both sides of it: just
inside there is mostly a gap, just outside there is papyrus. At a single place
that says little, for sheets touch and fibres come and go: it is right at 54 to
66 of 100 places. But it is a slight lean to the same side everywhere, so that
over a few hundred places of a neighbourhood it is hardly ever wrong. No model
is needed for it but fourteen weights, and those that were learnt on three
scrolls serve the others as well.

A cross-section is divided into square cells, and each cell keeps sums over the
pixels of sheets in it: how many there are, which way the sheets run, which way
they face, and how far it is from them to the next sheet.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

#: The weights are for pixels of about this size, in micrometres.
PIXEL = 18.7
#: How much the scan at 1, 2, 3 ... pixels outside of the surface, less that as
#: far inside of it, speaks for the side being told right. Learnt on PHerc.
#: 0139, 0332 and Paris 4, with their centre lines.
WEIGHTS = np.array([.24, .31, .18, -.04, -.07, -.06, -.02, -.01, -.01, 0, -.01,
                    -.02, 0, -.03], np.float32)
#: Side of a cell, in pixels.
CELL = 8
#: Planes are worked on in squares of so many cells, with so many more on every
#: side, that no more memory is needed than one such square takes.
SQUARES, MARGIN = 128, 8
#: One in so many pixels of the sheets is looked at closely.
EVERY = 3
#: Classes of the distance from one sheet to the next, in pixels, and as far
#: as one is looked for.
SPACING = np.array([3.5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 23, 26,
                    30, 35, 41], np.float32)
#: The sums that a cell holds: pixels of sheets; cosine and sine of twice the
#: angle across them; the lean of the scan as a vector (y, x) across them; the
#: pixels that were looked at for it, and the sum of its squares; pixels that
#: the scan covers; and how many distances are in each of the classes.
(PIXELS, COSINE, SINE, LEAN_Y, LEAN_X, SEEN, LEAN_2, COVERED,
 SPACINGS) = range(9)
SUMS = SPACINGS + len(SPACING) - 1


def across(sheet) -> tuple:
    """Cosine and sine of twice the angle across the sheets, everywhere."""
    mask = sheet.astype(np.float32)
    y, x = (gaussian_filter(mask, 1.5, order=o, truncate=3)
            for o in ((1, 0), (0, 1)))
    yy, yx, xx = (gaussian_filter(v, 2, truncate=3)
                  for v in (y * y, y * x, x * x))
    size = np.hypot(xx - yy, 2 * yx) + 1e-12
    return (xx - yy) / size, 2 * yx / size


@njit(cache=True, nogil=True)
def _sums(sheet, scan, cosine, sine, weights, spacing, y0, x0, out):
    """Adds to the cells of ``out``, of which the first begins at the pixel
    (y0, x0)."""
    height, width = scan.shape
    reach, far = len(weights), int(spacing[-1]) - 1
    low, high = reach + 1, reach + 2
    for y in range(max(y0, low),
                   min(y0 + out.shape[1] * CELL, height - high)):
        for x in range(max(x0, low),
                       min(x0 + out.shape[2] * CELL, width - high)):
            if not sheet[y, x] or scan[y, x] == 0:
                continue
            cell = out[:, (y - y0) // CELL, (x - x0) // CELL]
            cell[PIXELS] += 1
            if (y + x) % EVERY:
                continue
            cell[COSINE] += cosine[y, x]
            cell[SINE] += sine[y, x]
            angle = 0.5 * np.arctan2(sine[y, x], cosine[y, x])
            up, right = np.sin(angle), np.cos(angle)

            lean, whole = 0.0, True
            for step in range(1, reach + 1):
                for side in (1, -1):
                    b, a = y + side * step * up, x + side * step * right
                    i, j = int(b), int(a)
                    b, a = b - i, a - j
                    if scan[i, j] == 0 or scan[i + 1, j + 1] == 0:
                        whole = False
                        break
                    lean += side * weights[step - 1] * (
                        (1 - b) * ((1 - a) * scan[i, j] + a * scan[i, j + 1])
                        + b * ((1 - a) * scan[i + 1, j]
                               + a * scan[i + 1, j + 1]))
                if not whole:
                    break
            if whole:
                cell[LEAN_Y] += lean * up
                cell[LEAN_X] += lean * right
                cell[SEEN] += 1
                cell[LEAN_2] += lean * lean

            # To the next sheet on both sides, from middle to middle.
            thick, gap = 1, [0, 0]
            for side in (0, 1):
                left = 0
                for step in range(1, far + 1):
                    away = step if side else -step
                    i = int(np.floor(y + away * up + 0.5))
                    j = int(np.floor(x + away * right + 0.5))
                    if not (0 <= i < height and 0 <= j < width) \
                            or scan[i, j] == 0:
                        break
                    if not left:
                        if not sheet[i, j]:
                            left = step
                            thick += step - 1
                    elif sheet[i, j]:
                        gap[side] = step - left
                        break
            for side in (0, 1):
                if gap[side]:
                    group = 0
                    while group < len(spacing) - 2 \
                            and gap[side] + thick >= spacing[group + 1]:
                        group += 1
                    cell[SPACINGS + group] += 1


def sums_of(sheet, scan) -> np.ndarray:
    """(SUMS, rows, columns) sums over the cells of one plane; ``scan`` is 0
    outside of the scroll."""
    size = [-(-n // CELL) for n in scan.shape]
    covered = np.zeros([n * CELL for n in size], bool)
    covered[:scan.shape[0], :scan.shape[1]] = scan > 0
    out = np.zeros([SUMS, *size], np.float32)
    out[COVERED] = covered.reshape(size[0], CELL, size[1], CELL).sum((1, 3))
    for i, j in np.ndindex(*(-(-n // SQUARES) for n in size)):
        own = out[:, i * SQUARES:(i + 1) * SQUARES,
                  j * SQUARES:(j + 1) * SQUARES]
        if not own[COVERED].any():
            continue
        low = [max(k * SQUARES - MARGIN, 0) for k in (i, j)]
        part = tuple(slice(k * CELL, ((n + 1) * SQUARES + MARGIN) * CELL)
                     for k, n in zip(low, (i, j)))
        near = np.ascontiguousarray(sheet[part]) > 0
        _sums(near, np.ascontiguousarray(scan[part]), *across(near), WEIGHTS,
              SPACING, *((k * SQUARES - n) * CELL
                         for k, n in zip((i, j), low)), own)
    return out
