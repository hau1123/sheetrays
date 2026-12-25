"""Turn, outline and number of windings of drawn scrolls."""

import dbm
import json
import pickle

import numpy as np
import pytest
import tifffile
from scipy.ndimage import gaussian_filter

from sheetrays import cli, numbering, shell, spiral, store
from sheetrays.frame import Umbilicus
from sheetrays.rays import Rays
from sheetrays.thin import thin
from sheetrays.turns import oriented, sheets_per_turn, strands_of, turn_of
from sheetrays.volume import Volume
from sheetrays.windings import WindingMap, winding_map

SIZE = 640
CENTRE = np.array([300.0, 330.0])
PITCH = 16.0


def winding(turn, y, x):
    """Number of the winding on which a place lies, off the centre."""
    angle = np.arctan2(y, x)
    return np.hypot(y, x) * (1 + 0.15 * np.sin(2 * angle)) / PITCH \
        - turn * angle / (2 * np.pi)


def drawn(turn, planes=3, radius=250, seed=None, bite=0):
    """Planes of a scroll whose sheet comes back ``turn`` sheets further out
    after a turn with rising angle; ``seed`` knocks holes into it, and on one
    side the outer ``bite`` voxels are lost."""
    y, x = np.mgrid[:SIZE, :SIZE] - CENTRE[:, None, None]
    w, angle = winding(turn, y, x), np.arctan2(y, x)
    r = (w + turn * angle / (2 * np.pi)) * PITCH
    sheet = (abs(w - np.round(w)) * PITCH < 2) & (r > 20) \
        & (r < radius - bite * (abs(angle - 1) < 0.7))
    out = np.repeat(sheet[None], planes, 0)
    if seed is not None:
        rng = np.random.default_rng(seed)
        for plane in out:
            for a, b in rng.integers(0, SIZE - 30, (60, 2)):
                plane[a:a + 25, b:b + 25] = False
    return out


@pytest.mark.parametrize("turn", (1, -1, 2))
def test_turn_of_a_clean_scroll(turn):
    value, conducts = turn_of(drawn(turn), [CENTRE] * 3)
    assert abs(value - turn) < 0.05
    assert conducts > 0.3


@pytest.mark.parametrize("turn", (1, -1))
def test_turn_of_a_scroll_full_of_holes(turn):
    value, conducts = turn_of(drawn(turn, seed=1), [CENTRE] * 3)
    assert abs(value - turn) < 0.3
    assert conducts > 0


def test_rings_do_not_turn():
    value, _ = turn_of(drawn(0), [CENTRE] * 3)
    assert abs(value) < 0.05


def test_no_way_round_gives_no_turn():
    half = drawn(1)
    half[:, :, :330] = False
    value, conducts = turn_of(half, [CENTRE] * 3)
    assert np.isnan(value) and conducts == 0


def test_current_averages_two_ways_round():
    """One way round steps once outward, an equally good one three times."""
    first, second = np.array([0, 1, 0, 2]), np.array([1, 0, 2, 0])
    shift = np.array([0.0, 1, 0, 1])
    outward = np.array([0.0, 1, 0, 3])
    value, _ = sheets_per_turn(first, second, shift, outward,
                               np.full(4, 100.0), 3)
    assert np.isclose(value, 2)


def test_strands_are_ordered_and_face_outward():
    strands = strands_of(drawn(1)[0])
    assert 1 <= len(strands) < 12
    for pixels in strands:
        assert abs(np.diff(pixels, axis=0)).max() == 1
        strand = oriented(pixels, CENTRE)
        radius = pixels - CENTRE
        assert ((strand.outward * radius).sum(1) > 0).mean() > 0.98


def test_outline():
    y, x = np.mgrid[:SIZE, :SIZE] - CENTRE[:, None, None]
    r = np.hypot(y, x)
    mask = (abs(r / PITCH - np.round(r / PITCH)) * PITCH < 2) & (r < 249)
    mask[5:9, 5:9] = True                                 # a loose crumb
    assert abs(shell.outline(mask, CENTRE) - 242).max() < 12


@pytest.mark.parametrize("sheets", ("sheets", "blobs"))
def test_thinning_is_that_of_guo_and_hall(sheets):
    morphology = pytest.importorskip("skimage.morphology")
    mask = drawn(1, 1, seed=2)[0]
    if sheets == "blobs":
        noise = np.random.default_rng(0).random((300, 300))
        mask = gaussian_filter(noise, 2) > 0.5
    assert (thin(mask) == morphology.thin(mask)).all()


def test_shell_surface_follows_the_outline(tmp_path):
    heights = np.array([96.0, 288, 480])
    radii = np.repeat([[100.0], [120], [140]], shell.ANGLES, 1)
    radii[1, 100] = np.nan
    grid = shell.surface(heights, shell.smoothed(radii),
                         lambda z: np.stack([z * 0 + 5, z * 0 + 7], -1),
                         96, 481, 8)
    radius = np.hypot(grid[..., 1] - 5, grid[..., 2] - 7)
    assert np.allclose(radius[0], 100) and np.allclose(radius[-1], 140)
    assert shell.ROWS <= 5
    assert np.allclose(radius[12], 110)
    shell.write_tifxyz(tmp_path, grid, 8, "shell")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert np.allclose(meta["scale"][0], 1 / 8)
    assert np.allclose(tifffile.imread(tmp_path / "z.tif")[:, 0],
                       np.arange(96, 481, 8))


def test_map_of_a_plane_that_holds_only_crumbs():
    """Bits far out may be all that a plane across the scroll holds."""
    count, windings = 480, np.arange(10)
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
    step = np.stack([0 * angle, np.sin(angle), np.cos(angle)], 1)
    line = Umbilicus.along([[0, *CENTRE], [16, *CENTRE]])
    rays = Rays(line.line[0] + 60 * step, step,
                len(windings) * np.arange(count + 1),
                np.tile(np.float32(PITCH * windings), count),
                np.tile(windings, count), np.zeros(10 * count, np.float32))
    crumb = np.array([[0.0, 0.0], [0.0, 40.0]])
    found = winding_map(rays, [[], [crumb]], [0, 16], line, 0, 250).between(
        rays.origin, rays.origin + 9 * PITCH * step)
    assert abs(found - 9).max() < 0.1


def write_zarr(folder, data, chunk):
    folder.mkdir()
    (folder / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": data.shape, "chunks": [chunk] * 3,
        "dtype": "|u1", "compressor": None, "fill_value": 0, "order": "C",
        "filters": None, "dimension_separator": "."}))
    pad = [(0, -n % chunk) for n in data.shape]
    data = np.pad(data, pad)
    for index in np.ndindex(*(n // chunk for n in data.shape)):
        part = data[tuple(slice(i * chunk, (i + 1) * chunk) for i in index)]
        (folder / ".".join(map(str, index))).write_bytes(part.tobytes())


def test_boxes_and_every_nth_voxel_of_them(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.integers(1, 255, (70, 50, 90), np.uint8)
    write_zarr(tmp_path / "volume", data, 32)
    volume = Volume(tmp_path / "volume")
    padded = np.pad(data, 20)
    for _ in range(50):
        low = rng.integers(-20, 60, 3)
        high = low + rng.integers(1, 40, 3)
        high = np.minimum(high, np.array(data.shape) + 20)
        step = rng.integers(1, 40, 3)
        assert (volume.read(low, high, step) == padded[tuple(
            slice(a + 20, b + 20, s)
            for a, b, s in zip(low, high, step))]).all()


def for_the_fitter(turn, y, x):
    """The winding of a place as villa's fitter counts them. For it a scroll
    that turns CW begins a new one on the positive x axis."""
    if turn < 0:
        return winding(turn, y, x)
    return winding(0, y, x) - np.arctan2(y, x) / (2 * np.pi) % 1


@pytest.mark.parametrize("sense", ("ACW", "CW"))
def test_build_writes_the_whole_kit(tmp_path, capsys, sense):
    way = {"ACW": -1, "CW": 1}[sense]
    data = np.repeat(drawn(way, 1, bite=60), 5 * 192, 0).astype(np.uint8) * 255
    data[:192] = 0                      # the scroll starts a layer further up
    write_zarr(tmp_path / "surfaces", data, 192)
    (tmp_path / "umbilicus.json").write_text(json.dumps({"control_points": [
        {"z": z, "y": CENTRE[0], "x": CENTRE[1]} for z in (0, 959)]}))
    arguments = ["build", "--surfaces", str(tmp_path / "surfaces"),
                 "--umbilicus", str(tmp_path / "umbilicus.json"),
                 "--out", str(tmp_path / "kit"), "--grid", "64",
                 "--voxel-size", "9.6"]
    cli.main(arguments)
    rays, _ = store.read(tmp_path / "kit" / "winding_inference")
    assert len(rays) > 100
    facts = json.loads((tmp_path / "kit" / "facts.json").read_text())
    assert facts["spiral_outward_sense"] == sense
    assert 14 <= facts["num_windings"] <= 16
    low, *_, high = facts["windings_on_the_outline_5_25_50_75_95_percent"]
    assert 10 < low < 13 and 14 < high < 17

    # The shell stays on the last winding where that is lost.
    z, y, x = (tifffile.imread(tmp_path / "kit" / "outer_shell" / f"{c}.tif")
               for c in "zyx")
    on = for_the_fitter(way, y - CENTRE[0], x - CENTRE[1])
    assert np.percentile(abs(on - facts["num_windings"]), 98) < 1.2
    # The map knows the winding of every sheet.
    _, y, x = np.nonzero(drawn(way, 1, bite=60))
    places = np.stack([0 * y + 500, y, x], 1)[::50]
    windings = WindingMap.load(tmp_path / "kit" / "winding_map.npz")
    found = windings(places) + spiral.Renumbered(
        windings.frame, windings.centre, windings.sense)(places)
    off = found - for_the_fitter(way, *(places[:, 1:] - CENTRE).T)
    assert np.percentile(abs(off), 90) < 0.7
    capsys.readouterr()
    for away, answer in ((10, "winding 10,"), (30, "no sheet")):
        cli.main(["winding", str(tmp_path / "kit"), "500",
                  str(CENTRE[0] + 1), str(CENTRE[1] + away * PITCH)])
        assert capsys.readouterr().out.startswith(answer)
    # Every sheet that is seen gets its number, and two windings lie flat.
    points, offset, number = numbering.load(tmp_path / "kit" / "strands.npz")
    line = np.repeat(np.arange(len(number)), np.diff(offset))
    on = for_the_fitter(way, *(points[:, 1:] - CENTRE).T)
    assert (abs(on - number[line]) < 0.3).mean() > 0.98
    cli.main(["unroll", str(tmp_path / "kit"), "8", "9", "--z", "250", "900",
              "--out", str(tmp_path / "flat")])
    z, y, x = (tifffile.imread(tmp_path / "flat" / f"{c}.tif") for c in "zyx")
    on = for_the_fitter(way, y - CENTRE[0], x - CENTRE[1])
    # The strip begins where a winding does: its edge may lie on either side.
    half = np.argmax(np.diff(on[0, 5:]) < -0.5) + 6
    assert 0.5 < half / on.shape[1] < 0.6
    # The outer winding comes first.
    off = abs(on - np.where(np.arange(on.shape[1]) < half, 9, 8))
    assert np.percentile(off, 98) < 0.15
    assert abs(z[0, 0] - 250) < 2 and 880 < z[-1, 0] < 900
    # Painted with the surfaces it is white but for the holes.
    cli.main(["paint", str(tmp_path / "flat"), str(tmp_path / "surfaces"),
              "--depth", "4", "--out", str(tmp_path / "flat.tif")])
    picture = tifffile.imread(tmp_path / "flat.tif")
    assert picture.shape == (4 * 81 + 1, 4 * (on.shape[1] - 1) + 1)
    assert (picture > 127).mean() > 0.85
    # The surface lies right on the sheets, and with --rough nearly so.
    def met(folder):
        cli.main(["paint", str(folder), str(tmp_path / "surfaces"),
                  "--depth", "0", "--out", str(tmp_path / "met.tif")])
        return (tifffile.imread(tmp_path / "met.tif") > 127).mean()
    cli.main(["unroll", str(tmp_path / "kit"), "8", "9", "--z", "250", "900",
              "--rough", "--out", str(tmp_path / "rough")])
    assert met(tmp_path / "flat") > met(tmp_path / "rough") > 0.5
    # A surface that lies beside the sheets is moved onto them, holes and all.
    grid = shell.read_tifxyz(tmp_path / "rough")
    out = grid[..., 1:] - CENTRE
    grid[..., 1:] += 4 * out / np.linalg.norm(out, axis=-1, keepdims=True)
    grid[20:26, 40:60] = np.nan
    shell.write_tifxyz(tmp_path / "beside", grid, 8.0, "beside")
    cli.main(["settle", str(tmp_path / "kit"), str(tmp_path / "beside"),
              "--out", str(tmp_path / "moved")])
    assert met(tmp_path / "beside") < 0.4 < 0.95 < met(tmp_path / "moved")
    hole = np.isnan(shell.read_tifxyz(tmp_path / "moved")[..., 0])
    assert 0.8 < hole.sum() / 120 < 1.7
    # Of two windings near one sheet only the nearer one goes there.
    grid[..., 1:] += 2 * out / np.linalg.norm(out, axis=-1, keepdims=True)
    shell.write_tifxyz(tmp_path / "further", grid, 8.0, "further")
    for names in (["further"], ["beside", "further"]):
        cli.main(["settle", str(tmp_path / "kit"),
                  *(str(tmp_path / name) for name in names),
                  "--out", str(tmp_path / f"settled_{len(names)}")])
    assert met(tmp_path / "settled_1") > 0.9
    assert met(tmp_path / "settled_2" / "beside") > 0.95
    assert met(tmp_path / "settled_2" / "further") < 0.35
    # Every patch is on one winding, and so says its mark.
    cli.main(["patches", str(tmp_path / "kit"), "--z", "250", "900",
              "--first", "5", "--last", "9", "--out", str(tmp_path / "cut")])
    marks = json.loads((tmp_path / "cut" / "abs_winding.json").read_text())
    assert set(marks["collections"]) == set("56789")
    seen = 0
    for number, collection in marks["collections"].items():
        assert collection["metadata"]["winding_is_absolute"]
        for key, mark in collection["points"].items():
            assert mark["wind_a"] == int(number)
            grid = shell.read_tifxyz(tmp_path / "cut" /
                                     f"w{int(number):03d}_{int(key):05d}")
            grid = grid[np.isfinite(grid[..., 0])]
            on = for_the_fitter(way, *(grid[:, 1:] - CENTRE).T)
            assert np.percentile(abs(on - int(number)), 90) < 0.2
            assert np.linalg.norm(grid - mark["p"][::-1], axis=1).min() < 0.2
            seen += len(grid)
    assert seen > 5000

    inputs = json.loads((tmp_path / "kit" / "spiral-inputs.json").read_text())
    assert inputs["scroll"]["voxel_size_um"] == 9.6
    assert inputs["scroll"]["base_shape_zyx"] == [960, SIZE, SIZE]
    capsys.readouterr()
    cli.main(arguments)           # every layer is kept, so nothing is redone
    assert "layer 1 of" not in capsys.readouterr().out

    tracks = tmp_path / "tracks.dbm"
    cli.main(["tracks", str(tmp_path / "kit"), "--z", "400", "432",
              "--out", str(tracks), "--workers", "2"])
    with dbm.open(str(tracks)) as file:
        lines = {key: pickle.loads(file[key]) for key in file.keys()}
    assert {b"h:400", b"h:416", b"vy:320", b"vx:320"} <= set(lines)
    assert len(lines[b"h:400"]) > 0 and len(lines[b"vy:320"]) > 20
    for line in sum(lines.values(), []):
        assert line.dtype == np.int32
        assert 400 <= line[:, 0].min() and line[:, 0].max() < 432
        y, x = (line[:, 1:] - CENTRE).T
        angle = np.arctan2(y, x)
        r = np.hypot(y, x) * (1 + 0.15 * np.sin(2 * angle))
        turns = np.unwrap(2 * np.pi * r / PITCH - way * angle)
        assert np.ptp(turns) < np.pi         # it stays on one sheet
