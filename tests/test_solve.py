"""Whole numbers from links that do not all agree."""

import numpy as np

from sheetrays import regions, solve
from sheetrays.solve import Links

ROWS, COLUMNS = 40, 60


def sheets(wrong=0.0, seed=0):
    """Pieces in rows, a row for every winding: links along the rows, and
    counted ones across, a share of which is one too many."""
    rng = np.random.default_rng(seed)
    piece = np.arange(ROWS * COLUMNS).reshape(ROWS, COLUMNS)
    along = Links.of(piece[:, :-1].ravel(), piece[:, 1:].ravel(),
                     np.zeros(ROWS * (COLUMNS - 1)), 8, 8)
    count = (ROWS - 1) * COLUMNS
    across = Links.of(piece[:-1].ravel(), piece[1:].ravel(),
                      1 + (rng.random(count) < wrong), 3, 1.5)
    return Links.concatenate([along, across]), np.repeat(
        np.arange(ROWS), COLUMNS)


def moved(links, number):
    return regions.moved(links, [links], [], [0, len(number)], number)


def same(number, truth):
    off = number - truth
    return (off == np.median(off)).mean()


def test_costs():
    links = Links.of([0, 0, 0], [1, 2, 3], [1, 1, 1], 5, 2, [1, 1, 1])
    # One too few, two too few, and two too many.
    assert np.isclose(solve.cost(links, np.array([0, 0, -1, 3])),
                      5 + 5 * (1 + solve.FAR) + 2 + 1)
    assert solve.cost(links, np.array([4, 5, 5, 5])) == 0


def test_a_region_moves_as_a_whole():
    links, truth = sheets()
    number = truth.copy()
    region = np.zeros((ROWS, COLUMNS), int)
    region[10:30, 20:45] = 1
    number += region.ravel()
    # No piece can better it alone.
    least = solve.cost(links, number)
    for k in range(0, len(number), 7):
        for step in (-1, 1):
            other = number.copy()
            other[k] += step
            assert solve.cost(links, other) >= least
    assert same(number, truth) < 0.85
    assert same(moved(links, number), truth) == 1


def test_a_region_moves_through_many_layers(monkeypatch):
    monkeypatch.setattr(regions, "SLAB", 2)
    links, truth = sheets(wrong=0.05)
    layers, size = 9, len(truth)
    first = np.arange(layers + 1) * size
    piece = np.arange(size)
    within, beyond = [], []
    for k in range(layers):
        links, _ = sheets(wrong=0.05, seed=k)
        links.one, links.two = links.one + k * size, links.two + k * size
        within.append(links)
        if k:
            beyond.append(Links.of(piece + (k - 1) * size, piece + k * size,
                                   np.zeros(size), 8, 8))
    region = np.zeros((ROWS, COLUMNS), int)
    region[10:30, 20:45] = 1
    truth = np.tile(truth, layers)
    # Seen from a slab in the middle, the rest holds the region in place.
    number = truth + np.tile(region.ravel(), layers)
    assert same(number, truth) < 0.85
    every = Links.concatenate(within + beyond)
    found = regions.moved(every, within, beyond, first, number, workers=2)
    assert same(found, truth) > 0.99


def test_a_region_moves_by_several_windings_at_once():
    half = 50
    one = np.concatenate([np.arange(half - 1), np.arange(half, 2 * half - 1)])
    chains = Links.of(one, one + 1, np.zeros(len(one)), 8, 8)
    # Ten links say that the second chain lies on the winding of the first,
    # twelve that it lies three further out, and none one or two.
    here = np.arange(22)
    between = Links.of(here, here + half, np.where(here < 10, 0, 3), 1, 1)
    links = Links.concatenate([chains, between])
    truth = np.repeat([0, 3], half)
    number = np.zeros(2 * half, int)
    for step in 1, 2:
        assert solve.cost(links, number + step * (truth > 0)) \
            > solve.cost(links, number) > solve.cost(links, truth)
    assert same(moved(links, number), truth) == 1


def test_most_links_outvote_the_wrong_ones():
    links, truth = sheets(wrong=0.1)
    rng = np.random.default_rng(1)
    row, column = np.divmod(np.arange(len(truth)), COLUMNS)
    guess = truth + 1.5 * np.sin(row / 6 + column / 20) \
        + rng.normal(0, 0.3, len(truth))
    block, turn = [0, len(links)], [0, 1]
    pulled = solve.pulled(links, np.array(block), np.array(turn), guess)
    assert pulled.dtype == np.int32
    assert same(pulled, truth) > 0.9
    assert same(moved(links, pulled), truth) > 0.99
