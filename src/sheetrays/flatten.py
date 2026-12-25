"""Give a surface its true lengths.

A strip of windings is drawn by angle and height. Wherever the sheet runs at a
slant to them there is more papyrus between two places than between their rows
and columns, and letters on it look pressed together. Here every node of the
strip gets a place on a plane where its neighbours are as far away as they are
on the sheet, and the strip is cut again in even steps of that plane.

The plane is made as rigid as possible (Sorkine and Alexa, As-rigid-as-possible
surface modeling, 2007): by turns, every piece of the strip is turned to where
it lies in the plane, and then all pieces are put together with the least
error. That is a Poisson equation on a grid, and cosine transforms solve it at
once. Over a whole winding the rows stay level, as they are on the scroll.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

#: The steps from node to node are blurred over so many of them.
BLUR = 1.5
#: Where nodes are more than so many steps apart the strip is torn: no length
#: is taken for longer, and the longer it is, the less it counts.
TORN = 3.0
#: So many nodes of the new grid are found at a time.
NODES = 1 << 19
#: The plane is found on ever finer grids: every how many nodes, how often.
LEVELS = (16, 60), (8, 30), (4, 15), (2, 6)


def stretch(grid, step):
    """How long a surface, a grid (row, column, zyx), is between its nodes,
    in ``step`` voxels: the symmetric matrix [[a, b], [b, c]] that makes
    lengths on the sheet from steps on the grid, as an array (3, row, column),
    and the greater and the lesser of its stretches."""
    down, along = (gaussian_filter(np.gradient(grid, axis=k) / step,
                                   (BLUR, BLUR, 0), mode="nearest")
                   for k in (0, 1))
    a, b, c = ((p * q).sum(-1) for p, q in (
        (down, down), (down, along), (along, along)))
    # The square root of the matrix of the products.
    area = np.sqrt(np.maximum(a * c - b * b, 1e-12))
    matrix = np.stack([a + area, b, c + area]) / np.sqrt(a + c + 2 * area)
    middle = (matrix[0] + matrix[2]) / 2
    apart = np.hypot((matrix[0] - matrix[2]) / 2, matrix[1])
    return (matrix.astype(np.float32), (middle + apart).astype(np.float32),
            (middle - apart).astype(np.float32))


def _joined(down, along):
    """Places on a plane, (row, column, 2), whose differences to the next row
    and the next column come nearest to ``down`` and ``along``."""
    pull = np.zeros_like(down)
    for axis, want in enumerate((down, along)):
        want = np.moveaxis(want, axis, 0)
        between = (want[1:] + want[:-1]) / 2
        there = np.moveaxis(pull, axis, 0)
        there[:-1] -= between
        there[1:] += between
    rows, columns = down.shape[:2]
    waves = 4 - 2 * np.cos(np.pi * np.arange(rows) / rows)[:, None] \
        - 2 * np.cos(np.pi * np.arange(columns) / columns)
    waves[0, 0] = 1
    pull = dctn(pull, axes=(0, 1), norm="ortho")
    pull /= waves[..., None].astype(np.float32)
    return idctn(pull, axes=(0, 1), norm="ortho")


def _turned(place, matrix, sure, step, winding):
    """The plane once more, with every piece turned to where it lies in it.
    What is not ``sure`` stays more as it is, and over ``winding`` nodes and
    more the rows stay level."""
    a, b, c = matrix
    down, along = np.gradient(place, axis=(0, 1))
    right = down[..., 0] * a + (along[..., 0] + down[..., 1]) * b \
        + along[..., 1] * c
    left = down[..., 1] * a + (along[..., 1] - down[..., 0]) * b \
        - along[..., 0] * c
    angle = np.arctan2(left, right)
    whole = [gaussian_filter1d(k.sum(0), winding / 2, mode="nearest")
             for k in (sure * (angle - np.arctan2(b, c)), sure)]
    angle -= whole[0] / np.maximum(whole[1], 1e-6)
    right, left = np.cos(angle), np.sin(angle)
    turned = (np.stack([right * a - left * b, left * a + right * b], -1),
              np.stack([right * b - left * c, left * b + right * c], -1))
    return _joined(*(is_ + sure[..., None] * (step * new - is_)
                     for is_, new in zip((down, along), turned)))


def _finer(place, shape, times, step):
    """Places on a grid ``times`` as fine, of the given shape, whose nodes are
    ``step`` voxels apart."""
    at = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    off = place - np.stack(np.mgrid[:place.shape[0], :place.shape[1]],
                           -1) * times * step
    return np.stack([at[k] * step + map_coordinates(
        off[..., k], at / times, order=1, mode="nearest")
        for k in (0, 1)], -1).astype(np.float32)


def plane(grid, step, winding=None):
    """A place on a plane, (down, along) in voxels, for every node of a
    surface whose rows and columns are meant to be ``step`` apart. A winding
    has so many columns, or as many as there are."""
    matrix, most, _ = stretch(grid, step)
    torn = np.minimum(TORN / most, 1)
    matrix, sure = matrix * torn, torn ** 4
    shape = grid.shape[:2]
    winding = winding or shape[1]
    place, before = np.zeros((1, 1, 2), np.float32), max(shape)
    for every, turns in LEVELS:
        # Each node stands for those around it.
        some = np.s_[::every, ::every]
        share = gaussian_filter(sure, every / 2, mode="nearest")[some]
        part = np.stack([gaussian_filter(k * sure, every / 2, mode="nearest")
                         [some] for k in matrix]) / np.maximum(share, 1e-6)
        place = _finer(place, share.shape, before / every, step * every)
        for _ in range(turns):
            place = _turned(place, part, share, step * every, winding / every)
        before = every
    place = _finer(place, shape, before, step)
    along = np.gradient(place, axis=1).mean((0, 1))
    turn = np.arctan2(along[0], along[1])
    place = place @ np.array([[np.cos(turn), np.sin(turn)],
                              [-np.sin(turn), np.cos(turn)]], np.float32)
    return place - place.min((0, 1))


def evened(grid, step, winding=None):
    """A surface cut again, with rows and columns ``step`` voxels apart on the
    sheet itself, and nan beyond its edges. A winding has so many columns."""
    place = plane(grid, step, winding)
    shape = np.array(grid.shape[:2])
    down, along = np.gradient(place, axis=(0, 1))

    def seen(values, at):
        return np.stack([map_coordinates(values[..., k], at, order=1,
                                         mode="nearest")
                         for k in range(values.shape[-1])])

    size = np.floor(place.max((0, 1)) / step).astype(int) + 1
    out = np.empty((*size, 3), np.float32)
    few = 4
    tree = cKDTree(place[::few, ::few].reshape(-1, 2))
    wide = len(range(0, shape[1], few))
    few_rows = max(NODES // size[1], 1)
    for first in range(0, size[0], few_rows):
        rows = np.arange(first, min(first + few_rows, size[0]))
        want = np.stack(np.meshgrid(rows, np.arange(size[1]), indexing="ij")
                        ).reshape(2, -1) * float(step)
        _, near = tree.query(want.T)
        at = np.stack(np.divmod(near, wide)) * float(few)
        # Newton's steps from the nearest node.
        for _ in range(8):
            miss = want - seen(place, at)
            p, q = seen(down, at), seen(along, at)
            area = p[0] * q[1] - p[1] * q[0]
            area = np.where(abs(area) < 1, np.copysign(1, area), area)
            at += np.clip(np.stack([miss[0] * q[1] - miss[1] * q[0],
                                    p[0] * miss[1] - p[1] * miss[0]]) / area,
                          -few, few)
            at = np.clip(at, 0, (shape - 1)[:, None])
        values = seen(grid, at)
        values[:, np.hypot(*(want - seen(place, at))) > step / 2] = np.nan
        out[rows] = values.T.reshape(len(rows), size[1], 3)
    return out
