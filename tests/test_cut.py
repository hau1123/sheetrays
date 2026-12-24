"""Minimum cuts, against another solver."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

from sheetrays.cut import arranged, sink_side


def price(one, two, there, here, excess, sink):
    """What it costs to part the nodes like this."""
    return there[~sink[one] & sink[two]].sum() \
        + here[sink[one] & ~sink[two]].sum() \
        + np.maximum(excess, 0)[sink].sum() \
        + np.maximum(-excess, 0)[~sink].sum()


@pytest.mark.parametrize("seed", range(60))
def test_no_other_cut_costs_less(seed):
    rng = np.random.default_rng(seed)
    nodes, arcs = rng.integers(2, 80), rng.integers(1, 300)
    one = rng.integers(0, nodes, arcs).astype(np.int32)
    two = ((one + rng.integers(1, nodes, arcs)) % nodes).astype(np.int32)
    there = rng.integers(0, 20, arcs)
    here = rng.integers(0, 20, arcs) * (rng.random(arcs) < 0.7)
    excess = rng.integers(-30, 30, nodes) * (rng.random(nodes) < 0.6)

    start, head, back, arc = arranged(one, two, nodes)
    room = np.zeros(len(head), np.int32)
    room[arc], room[back[arc]] = there, here
    sink = sink_side(start, head, back, room, excess.astype(np.int64))

    source, end = np.full(nodes, nodes), np.full(nodes, nodes + 1)
    every = np.arange(nodes)
    graph = coo_matrix((
        np.r_[there, here, np.maximum(excess, 0), np.maximum(-excess, 0)],
        (np.r_[one, two, source, every], np.r_[two, one, every, end])),
        (nodes + 2, nodes + 2)).tocsr().astype(np.int32)
    assert price(one, two, there, here, excess, sink) \
        == maximum_flow(graph, nodes, nodes + 1).flow_value
