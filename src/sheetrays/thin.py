"""Thin the sheets in a plane to lines one pixel wide (Guo and Hall, 1989).

Gives what ``skimage.morphology.thin`` gives, but looks at the sheets only,
which are a tenth of the plane, and so takes a tenth of the time.
"""

from __future__ import annotations

import numpy as np
from numba import njit


def _table():
    """For every pattern of a pixel's neighbours, taken clockwise from the
    upper left as the bits of a number: 1 if the pixel may go in the first
    half of a round, 2 in the second, 3 in both."""
    out = np.zeros(256, np.uint8)
    for code in range(256):
        p9, p2, p3, p4, p5, p6, p7, p8 = (code >> k & 1 for k in range(8))
        parts = ((not p2 and (p3 or p4)) + (not p4 and (p5 or p6))
                 + (not p6 and (p7 or p8)) + (not p8 and (p9 or p2)))
        sides = min((p9 | p2) + (p3 | p4) + (p5 | p6) + (p7 | p8),
                    (p2 | p3) + (p4 | p5) + (p6 | p7) + (p8 | p9))
        if parts == 1 and sides in (2, 3):
            out[code] = (not ((p2 or p3 or not p5) and p4)) \
                + 2 * (not ((p6 or p7 or not p9) and p8))
    return out


TABLE = _table()


@njit(cache=True)
def thin_places(image, width, places, table):
    """Clear pixels of a flat image with an empty border, round by round, and
    return the places of those that stay."""
    beside = (-width - 1, -width, -width + 1, 1, width + 1, width, width - 1,
              -1)
    count = len(places)
    gone = np.empty(count, np.int64)
    removed = True
    while removed:
        removed = False
        for half in (1, 2):
            n = kept = 0
            for i in range(count):
                p = places[i]
                code = 0
                for k in range(8):
                    code |= image[p + beside[k]] << k
                if table[code] & half:
                    gone[n] = p
                    n += 1
                else:
                    places[kept] = p
                    kept += 1
            for i in range(n):
                image[gone[i]] = 0
            count = kept
            removed |= n > 0
    return places[:count]


def thin(mask):
    """The mask with every sheet thinned to a line."""
    image = np.pad(mask, 1).astype(np.uint8)
    flat = image.ravel()
    thin_places(flat, image.shape[1], np.flatnonzero(flat), TABLE)
    return image[1:-1, 1:-1].astype(bool)
