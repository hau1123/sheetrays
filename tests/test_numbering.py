"""Numbers of the strands of a drawn scroll."""

import numpy as np
import pytest

from sheetrays import numbering, odds
from sheetrays.gaps import gaps
from sheetrays.rays import Rays
from sheetrays.strands import Strands, strands_in

from test_scroll import CENTRE, PITCH, SIZE, drawn, winding

DEPTH = 96


def centre(z):
    return np.broadcast_to(CENTRE, (*np.shape(z), 2))


def strands_from(volume, z):
    """Strands in planes across and along a box that begins at height z."""
    return Strands.concatenate(
        [strands_in(volume[k], 0, (z + k, 0, 0)) for k in (0, 48)]
        + [strands_in(np.moveaxis(volume, axis, 0)[at], axis,
                      np.insert([z, 0], axis, at))
           for axis in (1, 2) for at in range(0, SIZE, 32)])


def counted(turn, z, count=300, wrong=0.0, seed=0):
    """Rays outward through the drawn scroll that count its sheets; a share
    of the steps is counted one too many."""
    rng = np.random.default_rng(seed)
    parts = []
    for angle in rng.uniform(-np.pi, np.pi, count):
        step = np.array([0, np.sin(angle), np.cos(angle)])
        first = rng.integers(2, 9)
        wound = np.arange(first, first + 6)
        r = (wound + turn * angle / (2 * np.pi)) * PITCH \
            / (1 + 0.15 * np.sin(2 * angle))
        level = np.arange(6) + np.r_[
            0, np.cumsum(rng.random(5) < wrong)]
        parts.append(Rays(
            np.array([[z + rng.integers(0, 60), *CENTRE]], float),
            step[None], np.array([0, 6]), r, level.astype(np.int32),
            np.ones(6, np.float32)))
    return Rays.concatenate(parts)


@pytest.mark.parametrize("turn", (1, -1))
def test_strands_get_the_number_of_their_winding(turn):
    # Every hole goes through half of the box.
    volume = np.concatenate([np.repeat(drawn(turn, 1, seed=k), DEPTH // 2, 0)
                             for k in (3, 4)])
    # Two sheets grow together for a while on one side.
    y, x = np.mgrid[:SIZE, :SIZE] - CENTRE[:, None, None]
    volume[:, (abs(np.arctan2(y, x) - 1) < 0.05) & (abs(
        winding(turn, y, x) - 7.5) < 0.5)] = True
    layers = [numbering.Layer(strands_from(volume, z), centre)
              for z in (0, DEPTH)]
    first = [0, len(layers[0]), sum(map(len, layers))]
    inside = [(*numbering.links_in(layer, counted(turn, z, wrong=0.05, seed=z),
                                   -turn, begin)[:2],
               numbering.links_beside(layer, gaps(layer, centre), -turn, begin,
                                      odds.WIDTH))
              for layer, z, begin in zip(layers, (0, DEPTH), first)]
    between = numbering.links_between(
        layers[0].rim(DEPTH - 1), layers[1].rim(DEPTH), *first[:2], -turn)
    assert len(between) > 50

    middle = np.concatenate([layer.middle() for layer in layers])
    truth = winding(turn, *(middle[:, 1:] - CENTRE).T)
    # From a guess that is wrong by up to two windings.
    guess = truth + 1.5 * np.sin(middle[:, 1] / 90) + 0.01 * middle[:, 0]
    number, held = numbering.numbers(inside, [between], first, guess)
    off = number - np.round(truth)
    assert (off == np.median(off)).mean() > 0.95
    assert held[0] > 0.99 and held[1] > 0.9 and held[2] > 0.75

    # Places in between get the winding that they are on.
    rng = np.random.default_rng(0)
    angle, radius = rng.uniform(-np.pi, np.pi, 500), rng.uniform(60, 180, 500)
    places = np.stack([rng.uniform(5, 85, 500),
                       CENTRE[0] + radius * np.sin(angle),
                       CENTRE[1] + radius * np.cos(angle)], 1)
    found = numbering.between_strands(
        layers[0], number[:first[1]], places, centre, -turn)
    known = np.isfinite(found)
    assert known.mean() > 0.9
    wrong = found - winding(turn, *(places[:, 1:] - CENTRE).T)
    assert (abs(wrong - np.nanmedian(wrong))[known] < 0.3).mean() > 0.95


def test_a_layer_without_strands_adds_nothing():
    layer = numbering.Layer(strands_in(np.zeros((9, 9), bool), 0, (0, 0, 0)),
                            centre)
    number = np.empty(0, int)
    assert len(numbering.long_rays(layer, number, centre, 1)) == 0
    points, length, winding = numbering.lines(layer, number, None, None)
    assert points.shape == (0, 3) and len(length) == len(winding) == 0


def test_strands_reach_the_rim_of_their_layer():
    plane = np.zeros((40, 100), bool)
    plane[:, 30:36] = True
    plane[:, 60:66] = True
    plane[15:25, 60:66] = False
    lines = strands_in(plane, 1, (400, 77, 0)).split()
    whole = max(lines, key=len)
    assert (whole[:, 1] == 77).all()
    assert {whole[0, 0], whole[-1, 0]} == {400, 439}
    # Those that end within the layer are thinned from there on only.
    assert {400, 439} < {z for line in lines for z in line[[0, -1], 0]}
    assert len(lines) == 3
