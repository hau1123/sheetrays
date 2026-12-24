"""What lies between strands that are side by side."""

import numpy as np

from sheetrays import gaps, numbering
from sheetrays.strands import Strands, strands_in

from test_scroll import CENTRE, SIZE, write_zarr

AIR, PAPYRUS = 45, 110


def centre(z):
    return np.broadcast_to(CENTRE, (*np.shape(z), 2))


def test_shades_of_air_and_papyrus():
    rng = np.random.default_rng(0)
    values = np.r_[np.zeros(50000), rng.normal(AIR, 6, 60000),
                   rng.normal(PAPYRUS, 15, 30000)]
    air, papyrus = gaps.shades(values.clip(0, 255).astype(np.uint8))
    assert abs(air - AIR) < 4 and abs(papyrus - PAPYRUS) < 8


def test_papyrus_tells_a_missed_sheet_from_a_wide_gap(tmp_path):
    # Round sheets, 8 voxels thick and 16 apart, that are seen on their inner
    # side. On the right every second one is not seen; on the left every
    # second one is not there.
    y, x = np.mgrid[:SIZE, :SIZE] - CENTRE[:, None, None]
    radius, angle = np.hypot(y, x), np.arctan2(y, x)
    sheet = np.floor(radius / 16).astype(int)
    inside = (sheet > 1) & (sheet < 14)
    odd, right, left = sheet % 2 == 1, abs(angle) < 1, abs(angle) > 2.1
    here = inside & ~(odd & left)
    seen = here & (radius % 16 < 3) & ~(odd & right)
    scan = np.where(here & (radius % 16 < 8), PAPYRUS, AIR)
    coarse = scan.reshape(SIZE // 4, 4, SIZE // 4, 4).mean((1, 3))
    (tmp_path / "scan").mkdir()
    write_zarr(tmp_path / "scan" / "2",
               np.repeat(coarse[None], 24, 0).astype(np.uint8), 32)

    layer = numbering.Layer(Strands.concatenate(
        [strands_in(seen, 0, (z, 0, 0)) for z in (0, 48)]), centre)
    found = gaps.Scan(tmp_path / "scan", 0)
    assert abs(found.air - AIR) < 3 and abs(found.papyrus - PAPYRUS) < 3
    side = gaps.gaps(layer, centre, found)
    inner, outer, lies = side.inner, side.outer, side.papyrus
    points = layer.strands.points
    one, two = (np.hypot(*(points[k, 1:] - CENTRE).T) for k in (inner, outer))
    where = np.arctan2(*(points[inner, 1:] - CENTRE).T)
    right, left = abs(where) < 0.9, abs(where) > 2.2
    both = right | left
    assert both.sum() > 200 and (~both).sum() > 200
    assert np.allclose((two - one)[both], 32, atol=3)
    assert np.allclose((two - one)[abs(abs(where) - 1.55) < 0.4], 16, atol=3)
    assert abs(np.median(lies[right]) / np.median(lies[left]) - 2) < 0.25

    # So a second winding between the two costs much less on the right, or is
    # more likely than not.
    links = numbering.links_beside(layer, side, 0)
    middle = layer.middle()[links.one, 1:] - CENTRE
    where = np.arctan2(*middle.T)
    second = np.where(links.windings > 1, -links.fewer, links.more)
    assert (links.windings[abs(where) > 2.2] == 1).all()
    assert np.median(second[abs(where) < 0.9]) < 0.5 * np.median(
        second[abs(where) > 2.2])


def test_without_a_scan_the_width_counts():
    y, x = np.mgrid[:SIZE, :SIZE] - CENTRE[:, None, None]
    radius = np.hypot(y, x)
    seen = (radius % 16 < 3) & (radius > 30) & (radius < 230)
    seen &= ~((abs(np.arctan2(y, x)) < 0.5) & (radius // 16 % 2 == 1))
    layer = numbering.Layer(strands_in(seen, 0, (0, 0, 0)), centre)
    side = gaps.gaps(layer, centre)
    where = np.arctan2(*(layer.strands.points[side.inner, 1:] - CENTRE).T)
    assert abs(np.median(side.papyrus[abs(where) < 0.4]) - 2) < 0.2
    assert abs(np.median(side.papyrus[abs(where) > 0.6]) - 1) < 0.1
    # Along the wide gaps the strands go on side by side for a shorter way.
    assert np.median(side.on[abs(where) < 0.4]) < np.median(
        side.on[abs(where) > 0.6])
