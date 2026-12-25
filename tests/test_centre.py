"""The centre of drawn scrolls, from the two faces of their sheets."""

import json
import zlib

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from test_scroll import write_zarr

from sheetrays import bucket, cli
from sheetrays.around import slopes, windings_around
from sheetrays.centre import (Centre, Section, line_through, png,
                              with_scroll)
from sheetrays.faces import CELL, COVERED, sums_of
from sheetrays.frame import Frame, Umbilicus

SIZE, PITCH, RADIUS = 480, 9.0, 200
LAYERS, DEPTH = 6, 32


def centre(z):
    """The centre runs aslant, and off the middle of the pictures."""
    return np.array([210 + 0.25 * z, 260 - 0.2 * z])


def drawn(z, lost=0.0, turned=1, seed=0):
    """Sheets and scan of a flattened scroll at one height. Inside of a sheet
    the scan is a little darker, outside a little brighter, under noise that
    hides it at a single place; a share of the sheets is not seen."""
    rng = np.random.default_rng(seed + int(z))
    y, x = np.mgrid[:SIZE, :SIZE] - centre(z)[:, None, None]
    y = 1.6 * y
    radius = np.hypot(y, x)
    out = radius / PITCH - np.arctan2(y, x) / (2 * np.pi)
    off = (out - np.round(out)) * PITCH
    noise = gaussian_filter(rng.normal(size=(SIZE, SIZE)), 1)
    outer, inner = (off > 1) & (off < 4), (off < -1) & (off > -4)
    scan = 110 + 60 * noise / noise.std() \
        + turned * 24 * (outer.astype(float) - inner)
    inside = radius < RADIUS
    holes = gaussian_filter(rng.normal(size=(SIZE, SIZE)), 6)
    sheet = (abs(off) < 1.5) & inside & (holes > np.quantile(holes, lost))
    return sheet, np.where(inside, np.clip(scan, 1, 255), 0).astype(np.uint8)


def solved(planes):
    known = slopes([sum(sums_of(*plane) for plane in planes)], 0, len(planes))
    return (known, *windings_around(known))


def test_the_faces_are_told_from_the_scan():
    for turned in (1, -1):
        known, _, _ = solved([drawn(z, turned=turned) for z in range(4)])
        y, x = (np.mgrid[:SIZE // CELL, :SIZE // CELL] + 0.5) * CELL \
            - centre(2)[:, None, None]
        out = known.up * 1.6 * y + known.right * x
        sure = (known.known > 0.9) & (np.hypot(1.6 * y, x) > 3 * PITCH)
        right = np.sign(known.odds * out)[sure] * turned > 0
        assert sure.sum() > 200 and right.mean() > 0.98


def test_windings_are_counted_without_a_centre():
    planes = [drawn(z, lost=0.3) for z in range(4)]
    _, around, _ = solved(planes)
    y, x = (np.mgrid[:SIZE // CELL, :SIZE // CELL] + 0.5) * CELL \
        - centre(2)[:, None, None]
    out = np.hypot(1.6 * y, x) / PITCH
    clear = (out > 2) & (out < RADIUS / PITCH - 2)
    slope = np.polyfit(out[clear], around[clear], 1)[0]
    assert -1.1 < slope < -0.85
    off = around + out
    assert np.std(off[clear]) < 1


@pytest.mark.parametrize("half", (False, True))
def test_centre_command(tmp_path, capsys, half):
    shape = LAYERS * DEPTH, SIZE, SIZE
    sheets, scan = np.zeros((2, *shape), np.uint8)
    for z in range(4, shape[0], 8):
        sheets[z], scan[z] = drawn(z, lost=0.3)
    if half:                                    # broken along the centre
        scan[:, :, 270:] = 0
    write_zarr(tmp_path / "surfaces", sheets * 255, DEPTH)
    write_zarr(tmp_path / "scan", scan, DEPTH)
    cli.main(["centre", "--surfaces", str(tmp_path / "surfaces"), "--volume",
              str(tmp_path / "scan"), "--scale", "4", "--out",
              str(tmp_path / "line.json")])
    points = json.loads((tmp_path / "line.json").read_text())["control_points"]
    assert len(points) == LAYERS
    line = Umbilicus(str(tmp_path / "line.json"))
    for point in points:
        z = (point["z"] + 0.5) / 4 - 0.5
        off = (line(point["z"]) + 0.5) / 4 - 0.5 - centre(z)
        assert np.hypot(1.6 * off[0], off[1]) < (3 if half else 1.5) * PITCH
    assert min(point["score"] for point in points) > 90
    told = capsys.readouterr().out
    assert ("without its centre" in told) == half and "trust" not in told
    assert (tmp_path / "line.png").read_bytes().startswith(b"\x89PNG")


def test_build_looks_for_a_centre_if_none_is_published(tmp_path, monkeypatch):
    around = np.pad(np.full((20, 20), 5.0), 2, constant_values=np.nan)
    section = Section(4.0, around, np.zeros((24, 24)), np.ones((24, 24)))
    asked = []

    def of(scroll):
        asked.append(scroll)
        found = Centre(np.array([[4.0, 90.0, 80.0]]), [section])
        return found, found.document(Frame.scaled(2))

    published = {"A": ["line.json"], "B": []}
    monkeypatch.setattr(bucket, "umbilici_of", published.get)
    monkeypatch.setattr(bucket, "surfaces_of", lambda scroll: ["m7"])
    monkeypatch.setattr(cli.centre, "of", of)
    assert cli.centre_for("A", tmp_path / "A") is None
    for _ in range(2):                         # it is kept for the next time
        file = cli.centre_for("B", tmp_path / "B")
        assert Umbilicus(file).line.round().tolist() == [[8, 180, 160]]
    assert asked == ["B"]


def test_the_score_says_how_many_sheets_face_away(tmp_path, capsys):
    y, x = np.mgrid[:40, :40] - 19.5
    away, around = np.arctan2(y, x), 30 - np.hypot(y, x)
    around[around < 11] = np.nan
    at = [0.0, 20 * CELL - 0.5, 20 * CELL - 0.5]
    scores = []
    for angle in (away, away + np.pi, np.zeros((40, 40))):
        found = Centre(np.array([at]),
                       [Section(0.0, around, angle, np.ones((40, 40)))])
        document = found.document(Frame.scaled(1))
        cli.write_centre(found, document, tmp_path / "line.json")
        scores.append(document["control_points"][0]["score"])
        assert ("trust" in capsys.readouterr().out) == (scores[-1] < 80)
    assert scores[:2] == [100, 0] and 45 <= scores[2] <= 55


def test_an_empty_volume_has_no_centre(tmp_path):
    write_zarr(tmp_path / "empty", np.zeros((32, 64, 64), np.uint8), 32)
    with pytest.raises(LookupError):
        cli.main(["centre", "--surfaces", str(tmp_path / "empty"), "--volume",
                  str(tmp_path / "empty"), "--out", str(tmp_path / "l.json")])


def test_what_a_scroll_is_packed_in_is_left_out():
    y, x = np.mgrid[:40, :40]
    around = 20.0 - np.hypot(y - 20, x - 20)
    around[around < 0] = np.nan

    def section(sure, high=1.0):
        return Section(0.0, around * high, around, np.full((40, 40), sure))

    found = [section(0.1), section(0.8), section(0.6), section(0.7, 0.1)]
    assert with_scroll(found) == found[1:3]
    with pytest.raises(LookupError):
        with_scroll(found[:1])


def test_the_line_takes_the_way_without_leaps():
    y, x = np.mgrid[:60, :60]
    one = 30.0 - np.hypot(y - 20, x - 20)
    two = np.maximum(one - 1, 30.0 - np.hypot(y - 20, x - 50))
    heights = np.arange(5) * 100.0
    line = line_through(heights, [one, one, two, one, one])
    assert abs(line - (20.5 * CELL - 0.5)).max() < CELL
    alone = line_through(heights[:1], [two])
    assert abs(alone[0, 1] - (50.5 * CELL - 0.5)) < CELL


def test_picture_file():
    colours = np.random.default_rng(0).integers(0, 255, (7, 5, 3), np.uint8)
    file = png(colours)
    data = file[file.index(b"IDAT") + 4:]
    rows = np.frombuffer(zlib.decompressobj().decompress(data), np.uint8)
    assert (rows.reshape(7, -1)[:, 1:].reshape(colours.shape) == colours).all()


def test_cells_know_how_much_of_them_is_covered():
    sheet, scan = np.zeros((20, 20), bool), np.zeros((20, 20), np.uint8)
    scan[4:, :12] = 9
    covered = sums_of(sheet, scan)[COVERED]
    assert covered.tolist() == [[32, 16, 0], [64, 32, 0], [32, 16, 0]]
