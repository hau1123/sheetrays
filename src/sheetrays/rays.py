"""Place rays through a scroll, count sheets on them, keep what has support."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .count import axes_for, count_rays


#: A ray reaches this many voxels to both sides of the point it is placed at.
HALF = 168


@njit(cache=True, parallel=True)
def _tensors(volume, points, reach, stride):
    """Structure tensor of the mask round each point, and its mask share."""
    n = len(points)
    tensor = np.zeros((n, 3, 3))
    share = np.zeros(n)
    steps = np.arange(-reach, reach + 1, stride)
    for p in prange(n):
        z0, y0, x0 = points[p]
        inside = 0
        for i in steps:
            for j in steps:
                for k in steps:
                    z, y, x = z0 + i, y0 + j, x0 + k
                    if (z < 2 or y < 2 or x < 2 or z >= volume.shape[0] - 2
                            or y >= volume.shape[1] - 2
                            or x >= volume.shape[2] - 2):
                        continue
                    inside += volume[z, y, x] > 127
                    w = np.exp(-2.0 * (i * i + j * j + k * k) / reach ** 2)
                    g0 = float(volume[z + 2, y, x]) - volume[z - 2, y, x]
                    g1 = float(volume[z, y + 2, x]) - volume[z, y - 2, x]
                    g2 = float(volume[z, y, x + 2]) - volume[z, y, x - 2]
                    tensor[p, 0, 0] += w * g0 * g0
                    tensor[p, 0, 1] += w * g0 * g1
                    tensor[p, 0, 2] += w * g0 * g2
                    tensor[p, 1, 1] += w * g1 * g1
                    tensor[p, 1, 2] += w * g1 * g2
                    tensor[p, 2, 2] += w * g2 * g2
        tensor[p, 1, 0] = tensor[p, 0, 1]
        tensor[p, 2, 0] = tensor[p, 0, 2]
        tensor[p, 2, 1] = tensor[p, 1, 2]
        share[p] = inside / len(steps) ** 3
    return tensor, share


def sheet_normals(volume, points, reach=16, stride=2):
    """(unit normal, flatness, mask share) of the sheets round each point.

    ``flatness`` is 1 where all sheets nearby face the same way and 0 where
    they face every way.
    """
    tensor, share = _tensors(volume, np.asarray(points, np.int64), reach,
                             stride)
    values, vectors = np.linalg.eigh(tensor)
    flatness = (values[:, 2] - values[:, 1]) / np.maximum(values[:, 2], 1e-9)
    return vectors[:, :, 2], flatness, share


@dataclass
class Rays:
    """Rays with sheet crossings. Levels rise outward."""

    origin: np.ndarray     # (n, 3) zyx voxels
    step: np.ndarray       # (n, 3) unit vectors
    offset: np.ndarray     # (n + 1,)
    crossing: np.ndarray   # depth of every crossing along its ray, voxels
    level: np.ndarray      # winding of every crossing, the ray's first is 0
    support: np.ndarray    # support of the step from it to the next crossing

    def __len__(self):
        return len(self.origin)

    def at(self, crossings) -> np.ndarray:
        """The places zyx of some of the crossings."""
        ray = np.searchsorted(self.offset, crossings, "right") - 1
        return self.origin[ray] \
            + self.crossing[crossings, None] * self.step[ray]

    @staticmethod
    def none() -> "Rays":
        return Rays(np.empty((0, 3)), np.empty((0, 3)), np.zeros(1, np.int64),
                    np.empty(0, np.float32), np.empty(0, np.int32),
                    np.empty(0, np.float32))

    @staticmethod
    def concatenate(parts: list["Rays"]) -> "Rays":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Rays.none()
        base = np.cumsum([0] + [len(p.crossing) for p in parts])
        return Rays(
            np.concatenate([p.origin for p in parts]),
            np.concatenate([p.step for p in parts]),
            np.concatenate([[0]] + [p.offset[1:] + b
                                    for p, b in zip(parts, base)]),
            np.concatenate([p.crossing for p in parts]),
            np.concatenate([p.level for p in parts]),
            np.concatenate([p.support for p in parts]))

    def cut(self, least_support, least_crossings=3) -> "Rays":
        """Rays split where the support of a step is less than
        ``least_support``; runs of fewer crossings are dropped."""
        return self._split(self.support >= least_support, least_crossings)

    def outward(self, centre) -> "Rays":
        """Rays from where they come closest to the umbilicus on. Before that
        they run inward, and count windings the wrong way."""
        flat = self.step[:, 1:]
        off = self.origin[:, 1:] - centre(self.origin[:, 0])
        closest = -(off * flat).sum(1) / ((flat * flat).sum(1) + 1e-9)
        return self._split(
            self.crossing >= np.repeat(closest, np.diff(self.offset)), 2)

    def _split(self, follows, least_crossings):
        """The runs of crossings that are followed by the next."""
        follows = follows.copy()
        follows[self.offset[1:] - 1] = False
        stop = np.flatnonzero(~follows) + 1
        start = np.r_[0, stop[:-1]].astype(int)
        long = stop - start >= least_crossings
        start, size = start[long], (stop - start)[long]
        offset = np.r_[0, np.cumsum(size)].astype(np.int64)
        index = np.arange(offset[-1]) + np.repeat(start - offset[:-1], size)
        support = self.support[index]
        support[offset[1:] - 1] = 0
        ray = np.searchsorted(self.offset, start, "right") - 1
        return Rays(self.origin[ray], self.step[ray], offset,
                    self.crossing[index],
                    self.level[index] - np.repeat(self.level[start], size),
                    support)


def place(volume, low, points, centre, *, half=HALF, least_flatness=0.5,
          least_outward=0.3):
    """Rays along the sheet normal through each point, turned outward.

    ``volume`` is a box of the surface volume whose first voxel is ``low``;
    ``points`` and ``centre(z)`` (the umbilicus, yx) are in volume voxels.
    Points without sheets, where sheets face every way, or where the normal
    is too close to a tangent to tell outward from inward, give no ray.
    """
    points = np.asarray(points, float)
    normal, flatness, share = sheet_normals(volume, np.rint(points - low))
    radius = points[:, 1:] - centre(points[:, 0])
    distance = np.linalg.norm(radius, axis=1)
    outward = (normal[:, 1:] * radius).sum(1) / np.maximum(distance, 1e-9)
    normal = normal * np.where(outward < 0, -1, 1)[:, None]
    ok = ((flatness >= least_flatness) & (abs(outward) >= least_outward)
          & (share > 0.02) & (distance > 1))
    axes = np.array([axes_for(v) for v in normal[ok]]).reshape(-1, 3, 3)
    return points[ok] - half * axes[:, 0], axes


def trace(volume, low, points, centre, *, half=HALF, **placing) -> Rays:
    """Rays through ``points`` of one box of the volume, with every sheet
    counted that they cross on their way outward."""
    origin, axes = place(volume, low, points, centre, half=half, **placing)
    lengths = np.full(len(origin), 2 * half + 1)
    number, depth, level, support = count_rays(
        volume, origin - low, axes, lengths)
    some = number > 1
    number = number[some]
    there = np.arange(depth.shape[1]) < number[:, None]
    return Rays(origin[some], axes[some, 0],
                np.r_[0, np.cumsum(number)].astype(np.int64),
                depth[some][there], level[some][there],
                support[some][there]).outward(centre)
