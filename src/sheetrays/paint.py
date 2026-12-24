"""Paint a flat surface with a volume: the scan itself, or predicted ink."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from .across import look, normals


def paint(volume, grid, *, across, pixel, depth, mean=False):
    """A picture of a surface: the largest value of ``volume`` within ``depth``
    voxels in front of it and behind it, or the mean of the values there.

    ``grid`` holds zyx places in voxels of the volume, rows and columns
    ``across`` voxels apart, and ``pixel`` is the side of a pixel.
    """
    step = pixel / across
    size = [int((n - 1) / step) + 1 for n in grid.shape[:2]]
    out = np.zeros(size, volume.dtype)
    normal = normals(grid)

    def places(block):
        at = np.mgrid[block] * step
        return (np.stack([map_coordinates(
            g[..., k], at, order=1, output=np.float32) for k in range(3)], -1)
            for g in (grid, normal))

    for block, value in look(volume, size, places,
                             np.arange(-depth, depth + 1)):
        out[block] = value.mean(0) if mean else value.max(0)
    return out
