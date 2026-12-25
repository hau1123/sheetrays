"""Paint a flat surface with a volume: the scan itself, or predicted ink."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from .across import look, normals


def paint(volume, grid, *, across, pixel, depth, mean=False):
    """A picture of a surface: the largest value of ``volume`` within ``depth``
    voxels in front of it and behind it, or the mean of the values there. For
    several depths there is a picture for each.

    ``grid`` holds zyx places in voxels of the volume, rows and columns
    ``across`` voxels apart, and ``pixel`` is the side of a pixel.
    """
    step = pixel / across
    size = [int((n - 1) / step) + 1 for n in grid.shape[:2]]
    depths = np.atleast_1d(depth)
    along = np.arange(-depths.max(), depths.max() + 1)
    out = np.zeros((len(depths), *size), volume.dtype)
    normal = normals(grid)

    def places(block):
        at = np.mgrid[block] * step
        return (np.stack([map_coordinates(
            g[..., k], at, order=1, output=np.float32) for k in range(3)], -1)
            for g in (grid, normal))

    for block, value in look(volume, size, places, along):
        for picture, far in zip(out, depths):
            near = value[abs(along) <= far]
            picture[block] = near.mean(0) if mean else near.max(0)
    return out if np.ndim(depth) else out[0]
