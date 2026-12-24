"""Voxels of the surfaces and voxels of the volume a spiral is fitted in."""

from __future__ import annotations

import json

import numpy as np

from .rays import Rays
from .web import load


class Frame:
    """Affine map between the zyx voxel coordinates of two volumes."""

    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, float).reshape(3, 4)

    @staticmethod
    def scaled(size: float) -> "Frame":
        """To a volume of the same extent, in which a voxel of this one is
        ``size`` voxels wide."""
        return Frame(np.c_[np.eye(3) * size, np.full(3, (size - 1) / 2)])

    def then(self, other: "Frame") -> "Frame":
        turn = other.matrix[:, :3]
        return Frame(np.c_[turn @ self.matrix[:, :3],
                           turn @ self.matrix[:, 3] + other.matrix[:, 3]])

    def inverse(self) -> "Frame":
        turn = np.linalg.inv(self.matrix[:, :3])
        return Frame(np.c_[turn, -turn @ self.matrix[:, 3]])

    @property
    def size(self) -> float:
        """Width of a voxel, measured in voxels of the other volume."""
        return float(abs(np.linalg.det(self.matrix[:, :3])) ** (1 / 3))

    @property
    def mirrors(self) -> bool:
        """Whether a section turned clockwise in one volume turns the other
        way in the other."""
        return bool(np.linalg.det(self.matrix[1:, 1:3]) < 0)

    def points(self, zyx) -> np.ndarray:
        return np.asarray(zyx) @ self.matrix[:, :3].T + self.matrix[:, 3]

    def rays(self, rays: Rays) -> Rays:
        step = rays.step @ self.matrix[:, :3].T
        length = np.linalg.norm(step, axis=1)
        return Rays(self.points(rays.origin), step / length[:, None],
                    rays.offset,
                    rays.crossing * np.repeat(length, np.diff(rays.offset)),
                    rays.level, rays.support)


class Umbilicus:
    """Centre line of a scroll; call it with z to get (n, 2) yx positions."""

    def __init__(self, path: str, shape=None):
        """``shape`` is that of the volume whose voxels are wanted, if the
        file may be in voxels of a finer level of it."""
        document = json.loads(load(path))
        width = document.get("metadata", {}).get("volume_width")
        factor = round(width / shape[2]) if width and shape else 1
        self._set(Frame.scaled(1 / factor).points(
            [[p["z"], p["y"], p["x"]] for p in document["control_points"]]))

    def _set(self, line):
        self.line = line[np.argsort(line[:, 0])]

    @staticmethod
    def along(line) -> "Umbilicus":
        """Through the points (n, 3) of a line."""
        out = object.__new__(Umbilicus)
        out._set(np.asarray(line, float))
        return out

    def moved(self, frame: Frame) -> "Umbilicus":
        return Umbilicus.along(frame.points(self.line))

    def __call__(self, z):
        z = np.asarray(z, float)
        return np.stack([np.interp(z, self.line[:, 0], self.line[:, k])
                         for k in (1, 2)], axis=-1)
