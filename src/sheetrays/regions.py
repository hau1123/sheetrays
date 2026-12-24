"""Move whole regions of a scroll by a winding where that lowers the costs.

Of all sets of pieces, however large, the one is found that lowers the costs
of the links most when its numbers rise by one, and this is repeated, up and
down in turn, until there is little left to gain. Such a set is a minimum cut
through the graph of the links (Bioucas-Dias and Valadao, Phase unwrapping via
graph cuts, IEEE Trans. Image Processing 16, 2007).

A large scroll is too much for one cut. So slabs of some layers are worked on
side by side, while the rest stays; then the whole scroll, but in groups of
pieces that hold together well, which also move by two or three windings at
once; and so on with other slabs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from .cut import arranged, sink_side
from .solve import Links, contradiction, cost

#: Layers in a slab, and the layers with which the first slab begins, in turn.
SLAB, BEGINS = 12, (0, -6, -3)
#: Two groups of pieces are joined if it costs at least so much to part them
#: by a winding, up and down together, and what comes of it is joined again,
#: so many times.
FIRM, JOINED = 15, 5
#: Moves are tried until every kind in turn lowers the costs by less than this
#: share, or so many times: in slabs, and in the whole scroll. There, large
#: parts may be off by some windings, which no moves by one can put right.
SLABS, WHOLE = (1e-3, 3, (1, -1)), (3e-4, 12, (1, -1, 2, -2, 3, -3))
#: Costs are made whole numbers for the cut after this multiplication; more
#: than this is never cut.
UNIT, MOST = 200, 1 << 29


def _pairs(one, two, count):
    """The pairs of groups that links join, the lower one first, and for every
    link its pair, or -1 if it lies within a group."""
    low, high = np.minimum(one, two), np.maximum(one, two)
    key = low.astype(np.int64) * count + high
    key[low == high] = -1
    order = np.argsort(key)
    key = key[order]
    new = np.diff(key, prepend=-1) > 0
    pair = np.empty(len(one), np.int32)
    pair[order] = np.cumsum(new, dtype=np.int32) - 1
    key = key[new]
    return ((key // count).astype(np.int32), (key % count).astype(np.int32),
            pair)


@njit(cache=True, nogil=True)
def _alone(one, two, windings, fewer, more, further, number, step, pair,
           turned, count):
    """What every pair of groups costs more if only its first group moves by
    ``step``, and if only its second does."""
    first, second = np.zeros(count), np.zeros(count)
    for k in range(len(one)):
        if pair[k] < 0:
            continue
        less, plus, beyond = fewer[k], more[k], further[k]
        off = number[two[k]] - number[one[k]] - windings[k]
        now = contradiction(off, less, plus, beyond)
        here = contradiction(off - step, less, plus, beyond) - now
        there = contradiction(off + step, less, plus, beyond) - now
        if turned[k]:
            here, there = there, here
        first[pair[k]] += here
        second[pair[k]] += there
    return first, second


@njit(cache=True, nogil=True)
def _laid(one, two, first, second, arc, back, count):
    """The costs of :func:`_alone` laid on the arcs between the groups and on
    the groups, for a cut in which group 0 stays."""
    room, excess = np.zeros(len(back), np.int32), np.zeros(count, np.int64)
    for p in range(len(one)):
        a, b = int(round(UNIT * first[p])), int(round(UNIT * second[p]))
        if one[p] == 0:
            excess[two[p]] += b
            continue
        # Where the costs grow less than evenly, a cut needs them higher. The
        # worse of the two moves is made to look worse still, so that nothing
        # is moved in error.
        if a + b < 0:
            a, b = (a, -a) if b >= a else (-b, b)
        # What is saved by moving one alone is lost again if the other follows.
        least = min(a, b, 0)
        this, other = (one[p], two[p]) if a < b else (two[p], one[p])
        excess[this] += least
        excess[other] -= least
        a, b = (0, a + b) if a < 0 else (a + b, 0) if b < 0 else (a, b)
        room[arc[p]], room[back[arc[p]]] = min(b, MOST), min(a, MOST)
    return room, excess


def _moved(links, number, group, count, gain, moves, steps):
    """Numbers of less cost, by moves of regions made of whole groups of
    pieces, by each of the ``steps`` in turn. Group 0 stays."""
    one, two = group[links.one], group[links.two]
    first, second, pair = _pairs(one, two, count)
    turned = one > two
    start, head, back, arc = arranged(first, second, count)
    least = cost(links, number)
    idle = 0
    for n in range(moves):
        step = steps[n % len(steps)]
        alone = _alone(*vars(links).values(), number, step, pair, turned,
                       len(first))
        way = sink_side(start, head, back,
                        *_laid(first, second, *alone, arc, back, count))
        new = number + step * way[group].astype(np.int32)
        now = cost(links, new)
        idle = idle + 1 if least - now <= gain * least else 0
        if now < least:
            number, least = new, now
        if idle == len(steps):
            break
    return number


@njit(cache=True)
def _join(one, two, tie, order, count):
    """Join groups two by two, those that hold together best first: (the new
    group of each, how many there are)."""
    into = np.full(count, -1, np.int32)
    groups = 0
    for k in order:
        if tie[k] < FIRM:
            break
        if into[one[k]] < 0 and into[two[k]] < 0:
            into[one[k]] = into[two[k]] = groups
            groups += 1
    for i in range(count):
        if into[i] < 0:
            into[i] = groups
            groups += 1
    return into, groups


def _groups(links, number):
    """Groups of pieces that hold together well: (the group of each piece, how
    many there are)."""
    size, count = len(links), len(number)
    tie = np.add(*_alone(*vars(links).values(), number, 1,
                         np.arange(size, dtype=np.int32),
                         np.zeros(size, bool), size))
    one, two = links.one, links.two
    group = np.arange(count, dtype=np.int32)
    for _ in range(JOINED):
        first, second, pair = _pairs(one, two, count)
        between = pair >= 0
        tie = np.bincount(pair[between], tie[between], len(first))
        into, count = _join(first, second, tie, np.argsort(-tie), count)
        group, one, two = into[group], into[first], into[second]
    return group, count


def moved(links, within, beyond, first, number, workers=1):
    """Whole numbers of less cost, by moves of whole regions. ``within`` holds
    those of the ``links`` that lie in each layer, ``beyond`` those from it to
    the next, and layer k the pieces from ``first[k]`` on."""
    number = np.array(number, np.int32)
    count = len(within)

    def slab(ends):
        # The layers next to the slab are held.
        low, high = max(ends[0] - 1, 0), min(ends[1] + 1, count)
        part = Links.concatenate(within[slice(*ends)] + beyond[low:high - 1])
        begin = first[low]
        part.one, part.two = part.one - begin, part.two - begin
        here = slice(*(int(first[k] - begin) for k in ends))
        group = np.zeros(first[high] - begin, np.int32)
        group[here] = np.arange(1, here.stop - here.start + 1)
        return _moved(part, number[begin:first[high]], group,
                      here.stop - here.start + 1, *SLABS)[here]

    was = cost(links, number)
    with ThreadPoolExecutor(workers) as pool:
        for begin in BEGINS:
            slabs = [(max(a, 0), min(a + SLAB, count))
                     for a in range(begin, count, SLAB) if a + SLAB > 0]
            for some in slabs[::2], slabs[1::2]:
                for (a, b), new in zip(some, pool.map(slab, some)):
                    number[first[a]:first[b]] = new
            number = _moved(links, number, *_groups(links, number), *WHOLE)
            now = cost(links, number)
            print(f"regions moved: costs {was:.0f} to {now:.0f}", flush=True)
            was = now
    return number
