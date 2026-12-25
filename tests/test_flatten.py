"""Surfaces are given their true lengths."""

import numpy as np

from sheetrays.flatten import evened, plane, stretch

STEP = 8.0


#: The roll leans over.
LEAN = np.array([[np.cos(0.2), np.sin(0.2), 0], [-np.sin(0.2), np.cos(0.2), 0],
                 [0, 0, 1]])


def sheet(down, along):
    """A rolled sheet at places (down, along) of it: bent only, and never
    stretched."""
    angle = along / 700
    return np.stack([down, 700 * np.sin(angle), 700 * np.cos(angle)],
                    -1) @ LEAN


def skewed(rows=160, columns=300):
    """Places on the sheet at uneven steps: (down, along)."""
    row, column = np.mgrid[:rows, :columns].astype(float)
    return (STEP * (1.3 * row + 4 * np.sin(column / 25)),
            STEP * (column + 6 * np.sin(column / 30) * np.cos(row / 40)))


def test_a_skewed_grid_becomes_even():
    grid = sheet(*skewed())
    _, most, least = stretch(grid, STEP)
    assert np.percentile(most, 95) > 1.35 and np.percentile(least, 5) < 0.85
    even = evened(grid, STEP)
    assert np.isfinite(even[..., 0]).mean() > 0.8
    for axis in (0, 1):
        apart = np.linalg.norm(np.diff(even, axis=axis), axis=-1)
        apart = apart[np.isfinite(apart)]
        assert abs(np.median(apart) - STEP) < 0.02 * STEP
        assert np.percentile(abs(apart - STEP), 95) < 0.05 * STEP
    # Rows and columns stay at right angles, and the surface where it was.
    down, along = (np.diff(even, axis=0)[:, :-1], np.diff(even, axis=1)[:-1])
    lean = (down * along).sum(-1) / STEP ** 2
    assert np.nanpercentile(abs(lean), 95) < 0.06
    down, y, x = (even[np.isfinite(even[..., 0])] @ LEAN.T).T
    off = np.hypot(y, x) - 700
    assert abs(off).max() < 0.5


def test_an_even_grid_stays_as_it_is():
    down, along = STEP * np.mgrid[:90, :140]
    grid = sheet(down, along)
    place = plane(grid, STEP)
    assert abs(place - np.stack([down, along], -1)).max() < 1.0
    even = evened(grid, STEP)
    shape = np.minimum(even.shape, grid.shape)
    same = even[:shape[0], :shape[1]] - grid[:shape[0], :shape[1]]
    assert np.nanmax(np.linalg.norm(same, axis=-1)) < 1.5


def test_a_tear_does_not_stretch_the_rest():
    down, along = STEP * np.mgrid[:100, :200]
    grid = sheet(down, along)
    # A third of the way along, the strip jumps to another sheet.
    out = grid @ LEAN.T * [0, 1 / 700, 1 / 700]
    grid[:, 70:] += 60 * (out @ LEAN)[:, 70:]
    place = plane(grid, STEP)
    apart = np.diff(place[..., 1], axis=1)
    left, right = apart[:, :60], apart[:, 80:]
    assert abs(np.median(left) / STEP - 1) < 0.02
    # The sheet outside it is longer by as much as it lies further out.
    assert abs(np.median(right) / STEP - 760 / 700) < 0.03


def test_rows_stay_level_over_many_windings():
    # Columns run at a slant to the rows, as on a scroll that was twisted.
    row, column = np.mgrid[:40, :3000].astype(float)
    grid = sheet(STEP * row, STEP * (column + 0.2 * row))
    place = plane(grid, STEP, winding=550)
    assert abs(place[..., 0] - STEP * row).max() < STEP
    assert len(evened(grid, STEP, 550)) < 43
