"""Layers cut about a piece of a cylinder, out of a volume whose values are
the distances from its axis."""

import json

import numpy as np
import pytest

from sheetrays import cli, shell
from sheetrays.paint import paint
from sheetrays.volume import Volume

RADIUS = 40.3
AXIS = 70


@pytest.fixture(scope="module")
def volume(tmp_path_factory):
    folder = tmp_path_factory.mktemp("volume")
    shape, chunks = (90, 140, 140), (32, 32, 32)
    (folder / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": shape, "chunks": chunks, "dtype": "<f4",
        "compressor": None, "fill_value": 0, "order": "C", "filters": None}))
    y, x = np.mgrid[:160, :160] - AXIS
    away = np.hypot(y, x).astype("<f4")
    for i, j, k in np.ndindex(3, 5, 5):
        tile = away[32 * j:32 * j + 32, 32 * k:32 * k + 32]
        (folder / f"{i}.{j}.{k}").write_bytes(
            np.broadcast_to(tile, chunks).tobytes())
    return folder


@pytest.mark.parametrize("rows, columns", [(1, 1), (-1, 1), (1, -1)])
def test_layers_run_inward(volume, tmp_path, rows, columns):
    z, angle = np.mgrid[12:80:4, 0:4.2:4 / RADIUS]
    grid = np.stack([z, AXIS + RADIUS * np.sin(angle),
                     AXIS + RADIUS * np.cos(angle)], -1)
    grid[5:8, 20:24] = np.nan
    grid = grid[::rows, ::columns]
    shell.write_tifxyz(tmp_path / "flat", grid, 4.0, "flat")
    cli.main(["layers", str(tmp_path / "flat"), str(volume), "--depth", "5",
              "--out", str(tmp_path / "layers.zarr")])
    stack = Volume(str(tmp_path / "layers.zarr"))
    assert stack.shape[0] == 11 and stack.dtype == np.float32
    assert abs(np.subtract(stack.shape[1:], 4 * np.subtract(
        grid.shape[:2], 1))).max() < 5
    stack = stack.read((0, 0, 0), stack.shape)
    # Nothing is made up where the surface has a hole.
    hole = (stack == 0).all(0)
    assert 0.02 < hole.mean() < 0.06
    assert (stack[:, ~hole] > 0).all()
    off = stack[:, ~hole] - (RADIUS - np.arange(-5, 6))[:, None]
    assert abs(off).max() < 0.2 and abs(off.mean(1)).max() < 0.05


def test_several_depths_are_painted_at_once(volume):
    z, angle = np.mgrid[12:80:4, 0:4.2:4 / RADIUS]
    grid = np.stack([z, AXIS + RADIUS * np.sin(angle),
                     AXIS + RADIUS * np.cos(angle)], -1)
    grid[5:8, 20:24] = np.nan
    source = Volume(str(volume))
    many = paint(source, grid, across=4, pixel=2, depth=(3, 1))
    assert many.shape[0] == 2
    for picture, depth in zip(many, (3, 1)):
        alone = paint(source, grid, across=4, pixel=2, depth=depth)
        assert np.array_equal(picture, alone)
        # The largest value is the one furthest out, of the nearest voxel.
        there = alone > 0
        assert there.mean() > 0.9
        off = alone[there] - RADIUS - depth
        assert abs(off).max() < 0.75 and abs(off.mean()) < 0.1
