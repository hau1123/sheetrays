"""Minimum cuts through large sparse graphs.

The nodes of a graph are to be parted into those that stay with the source and
those that go with the sink, at the least cost. Two trees of nodes grow, one
from the source and one from the sink. Where they touch, as much flow is sent
along them as fits. Nodes that this cuts off look for another parent in their
tree, and the trees grow on (Boykov and Kolmogorov, An experimental comparison
of min-cut/max-flow algorithms for energy minimization in vision, IEEE Trans.
Pattern Analysis and Machine Intelligence 26, 2004). That is quick where flow
has a short way to go, as it has between the links of a scroll.
"""

from __future__ import annotations

import numpy as np
from numba import njit

#: The tree that a node is in, and what stands in place of its parent.
FREE, SOURCE, SINK = 0, 1, 2
NONE, ROOT, LOST = -1, -2, -3
#: Farther than any node is from its root.
NOWHERE = 1 << 30


@njit(cache=True, nogil=True)
def arranged(one, two, count):
    """The arcs of a graph, node after node: (where those of each node begin,
    the node to which each leads, the arc that leads back, and the arc from
    ``one[k]`` to ``two[k]`` for every k)."""
    start = np.zeros(count + 1, np.int64)
    for k in range(len(one)):
        start[one[k] + 1] += 1
        start[two[k] + 1] += 1
    start = np.cumsum(start)
    free = start.copy()
    head = np.empty(2 * len(one), np.int32)
    back = np.empty(2 * len(one), np.int32)
    arc = np.empty(len(one), np.int32)
    for k in range(len(one)):
        there, here = free[one[k]], free[two[k]]
        free[one[k]] += 1
        free[two[k]] += 1
        head[there], head[here] = two[k], one[k]
        back[there], back[here] = here, there
        arc[k] = there
    return start, head, back, arc


@njit(cache=True, nogil=True)
def sink_side(start, head, back, room, excess):
    """Which nodes go with the sink in the smallest of the minimum cuts.

    ``room[k]`` is the cost of parting arc k, if its first node stays with the
    source and its second goes with the sink; ``excess`` what it costs if a
    node goes with the sink, or, below 0, if it stays. Both are whole numbers
    and are used up."""
    count = len(excess)
    tree = np.zeros(count, np.int8)
    parent = np.full(count, NONE, np.int32)     # the arc that leads there
    far = np.zeros(count, np.int32)             # steps to the root, as they
    seen = np.zeros(count, np.int32)            # were at this time
    # Nodes that may still grow, and nodes that lost their parent, in rings.
    active, waits = np.empty(count, np.int32), np.zeros(count, np.bool_)
    lost = np.empty(count, np.int32)
    first = waiting = now = 0
    for i in range(count):
        if excess[i] != 0:
            tree[i] = SOURCE if excess[i] > 0 else SINK
            parent[i], far[i], waits[i] = ROOT, 1, True
            active[waiting] = i
            waiting += 1
    p = -1
    while True:
        if p < 0:
            if waiting == 0:
                break
            p = active[first]
            first, waiting = (first + 1) % count, waiting - 1
            waits[p] = False
            if tree[p] == FREE:
                p = -1
                continue
        # Grow from p, until the other tree is met.
        met = -1
        outward = tree[p] == SOURCE
        for k in range(start[p], start[p + 1]):
            if (room[k] if outward else room[back[k]]) == 0:
                continue
            q = head[k]
            if tree[q] == FREE:
                tree[q], parent[q] = tree[p], back[k]
                far[q], seen[q] = far[p] + 1, seen[p]
                if not waits[q]:
                    waits[q] = True
                    active[(first + waiting) % count] = q
                    waiting += 1
            elif tree[q] != tree[p]:
                met = k if outward else back[k]
                break
            elif seen[q] <= seen[p] and far[q] > far[p]:
                parent[q] = back[k]                       # a shorter way
                far[q], seen[q] = far[p] + 1, seen[p]
        if met < 0:
            p = -1
            continue
        now += 1

        # How much flow fits through both trees and the arc between them?
        flow = np.int64(room[met])
        i = head[back[met]]
        while parent[i] != ROOT:
            flow = min(flow, room[back[parent[i]]])
            i = head[parent[i]]
        flow = min(flow, excess[i])
        i = head[met]
        while parent[i] != ROOT:
            flow = min(flow, room[parent[i]])
            i = head[parent[i]]
        flow = min(flow, -excess[i])

        # Send it. The nodes that are cut off are looked at from the roots on.
        room[met] -= flow
        room[back[met]] += flow
        begin, pending = 0, 0
        for side in (SOURCE, SINK):
            i = head[back[met]] if side == SOURCE else head[met]
            while True:
                k = parent[i]
                if k == ROOT:
                    excess[i] += flow if side == SINK else -flow
                    full = excess[i] == 0
                elif side == SOURCE:
                    room[back[k]] -= flow
                    room[k] += flow
                    full = room[back[k]] == 0
                else:
                    room[k] -= flow
                    room[back[k]] += flow
                    full = room[k] == 0
                if full:
                    parent[i] = LOST
                    begin = (begin - 1) % count
                    lost[begin] = i
                    pending += 1
                if k == ROOT:
                    break
                i = head[k]

        while pending:
            i = lost[begin]
            begin, pending = (begin + 1) % count, pending - 1
            outward = tree[i] == SOURCE
            best, least = -1, NOWHERE
            for k in range(start[i], start[i + 1]):
                q = head[k]
                if tree[q] != tree[i] or parent[q] == LOST \
                        or (room[back[k]] if outward else room[k]) == 0:
                    continue
                # Does its tree still hang on a root, and how far off?
                steps = 0
                while True:
                    if seen[q] == now:
                        steps += far[q]
                        break
                    steps += 1
                    if parent[q] == ROOT:
                        seen[q], far[q] = now, 1
                        break
                    if parent[q] == LOST:
                        steps = NOWHERE
                        break
                    q = head[parent[q]]
                if steps == NOWHERE:
                    continue
                if steps < least:
                    best, least = k, steps
                q = head[k]
                while seen[q] != now:
                    seen[q], far[q] = now, steps
                    steps -= 1
                    q = head[parent[q]]
            if best >= 0:
                parent[i], far[i], seen[i] = best, least + 1, now
                continue
            # No parent: the node is free, and so are those that hang on it.
            for k in range(start[i], start[i + 1]):
                q = head[k]
                if tree[q] != tree[i]:
                    continue
                if not waits[q] and (room[back[k]] if outward
                                     else room[k]) > 0:
                    waits[q] = True
                    active[(first + waiting) % count] = q
                    waiting += 1
                if parent[q] >= 0 and head[parent[q]] == i:
                    parent[q] = LOST
                    lost[(begin + pending) % count] = q
                    pending += 1
            tree[i], parent[i] = FREE, NONE
        if tree[p] == FREE:
            p = -1
    return tree == SINK
