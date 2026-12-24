"""Strands: the sheets of the surfaces thinned to lines, plane by plane.

A strand runs along one sheet from one place where sheets touch to the next.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import binary_dilation

from .thin import TABLE, thin_places

#: Shorter strands, in pixels, are dropped; as spurs if one end is free.
SHORTEST = 12
#: A plane along the scroll goes on straight for so many voxels above and
#: below its part of it, so that strands reach the rim.
BEYOND = 12
#: Where a square of so many pixels is full, there is no sheet but a flaw of
#: the surfaces, such as the empty edge of a scan taken for papyrus.
MASS = 64
#: What a pixel of a skeleton is. Of a branch point three neighbours are left.
_LINE, _BRANCH, _DONE = 1, 2, 3


@njit(cache=True)
def _follow(image, width, places):
    """The strands of a skeleton, given as a flat image and the places of its
    pixels: (places in order, strand after strand; where each strand begins;
    how many of its pixels touch a branch point)."""
    # Straight neighbours before diagonal ones: no corner is skipped.
    beside = (-width, -1, 1, width, -width - 1, -width + 1, width - 1,
              width + 1)
    for p in places:
        near = 0
        for b in beside:
            near += image[p + b] > 0
        if near >= 3:
            image[p] = _BRANCH
    order = np.empty(len(places), np.int64)
    offset = np.empty(len(places) + 1, np.int64)
    contact = np.zeros(len(places), np.int64)
    offset[0] = n = count = 0
    # From the ends first; what is left closes on itself.
    for closed in (False, True):
        for i in range(len(places)):
            p = places[i] if closed else places[-1 - i]
            if image[p] != _LINE:
                continue
            near = 0
            for b in beside:
                near += image[p + b] == _LINE
            if near > 1 and not closed:
                continue
            while p >= 0:
                image[p] = _DONE
                order[n] = p
                n += 1
                following = -1
                touches = False
                for b in beside:
                    touches |= image[p + b] == _BRANCH
                    if following < 0 and image[p + b] == _LINE:
                        following = p + b
                contact[count] += touches
                p = following
            count += 1
            offset[count] = n
    return order[:n], offset[:count + 1], contact[:count]


@njit(cache=True)
def _strands(image, width, places, table):
    """:func:`_follow` of what is left of the sheets of a flat image when they
    are thinned and spurs are cut off."""
    places = thin_places(image, width, places, table)
    order, offset, contact = _follow(image, width, places)
    for p in places:
        image[p] = 1
    # Spurs go, so that they do not interrupt the strand they sit on.
    for k in range(len(contact)):
        if offset[k + 1] - offset[k] < SHORTEST and 0 < contact[k] < 3:
            image[order[offset[k]:offset[k + 1]]] = 0
    places = places[image[places] > 0]
    return _follow(image, width,
                   thin_places(image, width, places, table))[:2]


def _sheets(mask):
    """The mask without what is far too thick for a sheet."""
    down, across = (n // MASS for n in mask.shape)
    full = mask[:down * MASS, :across * MASS].reshape(
        down, MASS, across, MASS).all((1, 3))
    if not full.any():
        return mask
    flaw = binary_dilation(np.pad(full, 1), np.ones((3, 3), bool))[1:, 1:]
    for axis in 0, 1:
        flaw = np.repeat(flaw, MASS, axis)
    return mask & ~flaw[:mask.shape[0], :mask.shape[1]]


def thinned(mask):
    """Strands of one plane of the surfaces: their pixels (n, 2) in order,
    strand after strand, and the length of each."""
    image = np.pad(_sheets(mask), 1).astype(np.uint8)
    flat = image.ravel()
    order, offset = _strands(flat, image.shape[1], np.flatnonzero(flat),
                             TABLE)
    length = np.diff(offset)
    keep = length >= SHORTEST
    pixels = np.stack(np.divmod(order[np.repeat(keep, length)],
                                image.shape[1]), -1) - 1
    return pixels, length[keep]


def strands_of(mask):
    """The strands of :func:`thinned` as a list."""
    pixels, length = thinned(mask)
    return np.split(pixels, np.cumsum(length)[:-1]) if len(length) else []


@dataclass
class Strands:
    """Strands in planes across the three axes."""

    points: np.ndarray     # (n, 3) zyx voxels, strand after strand
    offset: np.ndarray     # (m + 1,) where each strand begins
    axis: np.ndarray       # (m,) the axis across which its plane lies

    def __len__(self):
        return len(self.axis)

    @staticmethod
    def concatenate(parts) -> "Strands":
        points = [p.points for p in parts] or [np.empty((0, 3), np.int32)]
        length = [np.diff(p.offset) for p in parts]
        return Strands(np.concatenate(points),
                       np.r_[0, np.cumsum(np.concatenate([[0], *length]))[1:]],
                       np.concatenate([np.empty(0, np.int8),
                                       *(p.axis for p in parts)]))

    def split(self):
        """A list of the lines."""
        return np.split(self.points, self.offset[1:-1]) if len(self) else []

    def inside(self, centre, radii):
        """The strands that lie mostly within so far from the umbilicus, given
        for equal steps of the angle atan2(y, x) from 0."""
        off = self.points[:, 1:] - centre(self.points[:, 0])
        step = np.arctan2(off[:, 0], off[:, 1]) / (2 * np.pi) * len(radii)
        within = np.hypot(*off.T) < radii[step.astype(int) % len(radii)]
        length = np.diff(self.offset)
        keep = np.add.reduceat(within, self.offset[:-1]) * 2 > length \
            if len(self) else np.zeros(0, bool)
        return Strands(self.points[np.repeat(keep, length)],
                       np.r_[0, np.cumsum(length[keep])], self.axis[keep])

    def chords(self, height, size=64):
        """The strands in the plane across at one height as (n, 2) lines of
        straight steps over about ``size`` pixels each. Shorter steps would
        go astray by a pixel here and there, and with them any direction
        read off them."""
        first = self.points[self.offset[:-1]]
        length = np.diff(self.offset)
        out = []
        for k in np.flatnonzero((self.axis == 0) & (first[:, 0] == height)
                                & (length >= size // 2)):
            steps = max(round(length[k] / size), 1)
            at = np.linspace(0, length[k] - 1, steps + 1).astype(int)
            out.append(self.points[self.offset[k] + at, 1:])
        return out


def strands_in(plane, axis, corner):
    """Strands in one plane of the surfaces across ``axis``, whose first pixel
    is the voxel ``corner``."""
    if axis == 0:
        pixels, length = thinned(plane)
    else:
        pixels, length = thinned(
            np.pad(plane, ((BEYOND, BEYOND), (0, 0)), "edge"))
        pixels[:, 0] -= BEYOND
        # Only what lies inside; a strand may leave and come back.
        inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < len(plane))
        new = np.ones(len(pixels), bool)
        new[1:] = ~inside[:-1]
        new[np.cumsum(length)[:-1]] = True
        run = np.cumsum(new)[inside]
        pixels = pixels[inside]
        size = np.bincount(run)
        pixels = pixels[size[run] >= SHORTEST]
        length = size[size >= SHORTEST]
    points = np.insert(pixels, axis, 0, 1) + corner
    return Strands(points.astype(np.int32), np.r_[0, np.cumsum(length)],
                   np.full(len(length), axis, np.int8))
