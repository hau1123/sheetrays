"""Counting on scrolls drawn with known windings, and the store format."""

import json

import numpy as np
import pytest

from sheetrays import store
from sheetrays.count import (SPACING, WIDTH, axes_for, count_rays,
                             level_at)
from sheetrays.frame import Frame
from sheetrays.kit import settled
from sheetrays.rays import HALF, Rays, sheet_normals, trace
from sheetrays.volume import Volume

PITCH = 16.0
SIZE = 640
CENTRE = np.array([SIZE / 2, SIZE / 2])


def centre(z):
    return np.broadcast_to(CENTRE, (*np.shape(z), 2))


def winding(y, x):
    """Continuous winding number of a spiral sheet at positions."""
    dy, dx = y - CENTRE[0], x - CENTRE[1]
    return np.hypot(dy, dx) / PITCH - np.arctan2(dy, dx) / (2 * np.pi)


@pytest.fixture(scope="module")
def spiral():
    """A spiral sheet 4 voxels thick, 160 slices high."""
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    w = winding(y, x)
    sheet = abs(w - np.round(w)) * PITCH < 2
    return np.repeat((sheet * 255).astype(np.uint8)[None], 160, axis=0)


def points(radius=200, n=24):
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[np.full(n, 80), CENTRE[0] + radius * np.sin(angle),
                 CENTRE[1] + radius * np.cos(angle)]


def check_levels(rays):
    """Levels must rise by the true number of windings between crossings."""
    assert len(rays)
    for r in range(len(rays)):
        a, b = rays.offset[r:r + 2]
        at = rays.origin[r] + rays.crossing[a:b, None] * rays.step[r]
        true = np.round(winding(at[:, 1], at[:, 2]))
        # A ray that crosses the cut of the angle sees the number jump by one;
        # count along the ray instead, where the sheet order is unambiguous.
        turns = np.arctan2(at[:, 1] - CENTRE[0], at[:, 2] - CENTRE[1])
        jump = np.round(np.diff(turns, prepend=turns[0]) / (2 * np.pi))
        true = true + np.cumsum(jump)
        assert np.array_equal(np.diff(true), np.diff(rays.level[a:b]))


def test_normals_point_along_the_radius(spiral):
    p = points()
    normal, flatness, share = sheet_normals(spiral, p.astype(int))
    radius = p[:, 1:] - CENTRE
    radius /= np.linalg.norm(radius, axis=1)[:, None]
    assert (abs((normal[:, 1:] * radius).sum(1)) > 0.98).all()
    assert (flatness > 0.8).all()
    assert (share > 0.1).all()


def test_counts_every_winding_outward(spiral):
    rays = trace(spiral, np.zeros(3), points(), centre, half=100).cut(0.5)
    assert len(rays) == 24
    check_levels(rays)
    radius = rays.origin[:, 1:] - CENTRE
    assert ((radius * rays.step[:, 1:]).sum(1) > 0).all()


def test_counts_a_sheet_that_has_a_hole(spiral):
    """The two sheets round a hole are two windings apart, not one."""
    holed = spiral.copy()
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    w = winding(y, x)
    here = (abs(w - 13) < 0.5) & (abs(y - CENTRE[0]) < 9) & (x > CENTRE[1])
    holed[71:90, here] = 0
    p = np.array([[80.0, CENTRE[0], CENTRE[1] + 200]])
    whole = trace(spiral, np.zeros(3), p, centre, half=100).cut(0.5)
    rays = trace(holed, np.zeros(3), p, centre, half=100).cut(0.5)
    assert len(whole) == len(rays) == 1
    assert len(rays.crossing) == len(whole.crossing) - 1
    assert rays.level[-1] == whole.level[-1]
    check_levels(rays)


def test_counts_sheets_that_stick_together(spiral):
    stuck = spiral.copy()
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    w = winding(y, x)
    stuck[:, (w > 12) & (w < 13) & (x > CENTRE[1]) & (abs(y - 320) < 30)] = 255
    p = np.array([[80.0, CENTRE[0], CENTRE[1] + 200]])
    rays = trace(stuck, np.zeros(3), p, centre, half=100).cut(0.5)
    assert len(rays) == 1 and rays.level[-1] == len(rays.crossing) + 1
    check_levels(rays)


def test_does_not_count_specks(spiral):
    specked = spiral.copy()
    specked[78:83, 318:323, 527:531] = 255
    p = np.array([[80.0, CENTRE[0], CENTRE[1] + 200]])
    rays, clean = (trace(volume, np.zeros(3), p, centre, half=100)
                   for volume in (specked, spiral))
    assert np.array_equal(rays.level, clean.level)
    assert np.allclose(rays.crossing, clean.crossing, atol=1)


def test_support_is_full_on_clean_sheets(spiral):
    axes = axes_for([0, 0, 1])[None]
    origin = np.array([[80.0, CENTRE[0], CENTRE[1] + 60]])
    number, depth, level, support = count_rays(
        spiral, origin, axes, np.array([200]))
    n = number[0]
    assert n in (12, 13)
    assert np.allclose(np.diff(depth[0, :n]), PITCH, atol=1.01)
    assert np.array_equal(level[0, :n], np.arange(n))
    assert (support[0, 1:n - 2] > 0.95).all()


def test_level_between_crossings():
    depth, level = np.array([10.0, 20, 40]), np.array([0, 1, 2])
    assert level_at(15, depth, level) == 0.5
    assert level_at(30, depth, level) == 1.5
    assert np.isnan(level_at(5, depth, level))


def test_cut_keeps_only_supported_runs():
    whole = Rays(np.arange(6.0).reshape(2, 3), np.eye(3)[:2],
                 np.array([0, 8, 12]), np.arange(12.0),
                 np.array([0, 1, 3, 4, 5, 7, 8, 9, 0, 1, 2, 3]),
                 np.array([1, 1, 0.2, 1, 0.9, 0.9, 0.1, 0, 1, 1, 1, 0]))
    rays = whole.cut(0.8, 3)
    assert np.diff(rays.offset).tolist() == [3, 4, 4]
    assert rays.crossing.tolist() == [*range(7), *range(8, 12)]
    assert rays.level.tolist() == [0, 1, 3, 0, 1, 3, 4, 0, 1, 2, 3]
    assert rays.support.tolist() == [1, 1, 0, 1, 0.9, 0.9, 0, 1, 1, 1, 0]
    assert (rays.origin == whole.origin[[0, 0, 1]]).all()
    assert len(whole.cut(0, 9)) == 0
    assert np.diff(whole.cut(0, 2).offset).tolist() == [8, 4]


def some_rays():
    return Rays(np.array([[1.0, 2, 3], [4, 5, 6]]),
                np.array([[0.0, 1, 0], [0, 0, 1]]),
                np.array([0, 3, 5]), np.array([1.0, 2, 3, 4, 5], np.float32),
                np.array([0, 1, 3, 0, 2]), np.zeros(5, np.float32))


def test_store_round_trip_and_scale(tmp_path):
    rays = some_rays()
    manifest = store.write(tmp_path / "s", Frame.scaled(4).rays(rays),
                           source={"a": 1})
    back, read = store.read(tmp_path / "s")
    assert read == manifest
    assert np.allclose(back.origin, (rays.origin + 0.5) * 4 - 0.5)
    assert np.allclose(back.crossing, rays.crossing * 4)
    assert back.level.tolist() == rays.level.tolist()


def test_frames_move_rays_and_back():
    turn = np.radians(30)
    matrix = 1.5 * np.array([[1, 0, 0],
                             [0, np.cos(turn), -np.sin(turn)],
                             [0, np.sin(turn), np.cos(turn)]])
    frame = Frame(np.c_[matrix, [3, 4, 5]])
    rays = some_rays()
    there = frame.rays(rays)
    ends = [r.origin[0] + r.crossing[2] * r.step[0] for r in (rays, there)]
    assert np.allclose(frame.points(ends[0]), ends[1])
    assert np.allclose(np.linalg.norm(there.step, axis=1), 1)
    back = frame.inverse().rays(there)
    assert np.allclose(back.origin, rays.origin)
    assert np.allclose(back.crossing, rays.crossing)
    same = frame.then(frame.inverse())
    assert np.allclose(same.points(rays.origin), rays.origin)
    assert frame.size == pytest.approx(1.5) and not frame.mirrors
    assert Frame(np.c_[np.diag([-1, -1, 1]), np.zeros(3)]).mirrors


def test_store_refuses_a_changed_manifest(tmp_path):
    store.write(tmp_path, some_rays(), source={})
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["num_rays"] = 3
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        store.read(tmp_path)


def test_official_loader_reads_the_store(tmp_path, spiral):
    """Runs when villa/spiral-fitting is importable."""
    pytest.importorskip("torch")
    official = pytest.importorskip("winding_supervision")
    rays = trace(spiral, np.zeros(3), points(), centre, half=100).cut(0.5)
    store.write(tmp_path, rays, source={})
    loaded = official.load_winding_inference_store(
        tmp_path, "cpu", z_range=(0, 160), z_to_umbilicus_yx=centre)
    assert loaded.num_z_eligible_rays == len(rays)
    assert loaded.num_inward_rays == 0
    assert (loaded.sample_adjacent(50)["target"] == 1).all()


def test_volume_reads_across_chunks_and_edges(tmp_path):
    data = np.random.default_rng(0).integers(0, 255, (7, 9, 11), np.uint8)
    (tmp_path / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": data.shape, "chunks": [4, 4, 4],
        "dtype": "|u1", "compressor": None, "fill_value": 0, "order": "C",
        "filters": None, "dimension_separator": "/"}))
    padded = np.zeros((8, 12, 12), np.uint8)
    padded[:7, :9, :11] = data
    for i, j, k in np.ndindex(2, 3, 3):
        chunk = padded[4 * i:4 * i + 4, 4 * j:4 * j + 4, 4 * k:4 * k + 4]
        file = tmp_path / str(i) / str(j) / str(k)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(chunk.tobytes())
    volume = Volume(tmp_path)
    box = volume.read((-2, 3, 5), (9, 12, 13))
    want = np.pad(data, ((2, 2), (0, 3), (0, 2)))[:, 3:12, 5:13]
    assert np.array_equal(box, want)


def test_default_bundle_reaches_into_neighbouring_chunks_only():
    assert HALF < 192 and (WIDTH - 1) / 2 * SPACING <= 192


@pytest.mark.parametrize("seen, downward, left_handed, expected", [
    ("CW", False, False, ("CW", False, False, True)),
    ("ACW", False, False, ("CW", False, False, False)),
    ("ACW", None, False, ("ACW", True, False, True)),
    ("CW", None, False, ("CW", False, False, True)),
    ("CW", True, None, ("CW", True, True, True)),
    ("CW", None, None, ("CW", None, None, True)),
    (None, True, False, ("ACW", True, False, True)),
    (None, None, False, (None, None, False, True))])
def test_orientation(seen, downward, left_handed, expected):
    assert settled(seen, downward, left_handed) == expected
