"""Find the whole numbers that agree best with many links between them.

A link says how many windings one piece of a sheet lies further out than
another. Many links are wrong, and there is no telling which: a sheet was
missed, or two sheets that touch look like one. So every link that the numbers
contradict has a cost, and the sum of all costs is made small. As the cost
hardly grows with the size of the contradiction, a few links may be wrong by a
whole winding, and the others hold. The unwrapping of a phase is the same task.

Here all numbers are pulled into place together, as real numbers, by least
squares with weights that are set anew several times. After that whole regions
are moved (see regions.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

#: A contradiction by n windings costs 1 + FAR * (n - 1) times as much as one
#: by a single winding, if nothing else is said.
FAR = 0.2
#: While the numbers are pulled, differences smaller than this count by their
#: square.
SOFT = 0.1
#: The weights are set anew this many times: a link that is off by r counts as
#: r ** (2 - p). First p is 1, so that the sum of sizes is made small. Then it
#: rises, and links that contradict each other no longer meet halfway: the
#: least supported gives way by a whole winding, and the others hold.
WEIGHINGS = 1, 1, 2, 2
#: Rounds of conjugate gradients after each time, at most.
ROUNDS = 100
#: Pull of every piece towards the number it starts from.
TIE = 1e-4
#: In the end the pieces are pulled to the nearest whole number, ever harder.
#: The first pull is weak, so that large parts of the scroll that lie between
#: two numbers move together to one of them.
WHOLE = 0.01, 0.1, 1


@dataclass
class Links:
    """Links between pieces: ``windings[k]`` of them lie from piece ``one[k]``
    out to piece ``two[k]``. It costs ``fewer[k]`` if the numbers of the two
    have one less between them, ``more[k]`` if they have one more, and
    ``further[k]`` for each beyond that."""

    one: np.ndarray
    two: np.ndarray
    windings: np.ndarray
    fewer: np.ndarray
    more: np.ndarray
    further: np.ndarray

    def __len__(self):
        return len(self.one)

    @staticmethod
    def of(one, two, windings, fewer, more, further=None):
        size = len(one)
        costs = [np.broadcast_to(np.asarray(c, np.float32), size)
                 for c in (fewer, more, FAR * np.asarray(more)
                           if further is None else further)]
        return Links(np.asarray(one, np.int32), np.asarray(two, np.int32),
                     np.asarray(windings, np.float32), *costs)

    @staticmethod
    def concatenate(parts):
        return Links(*(np.concatenate([getattr(p, k) for p in parts])
                       for k in Links.__annotations__))

    def part(self, begin, end):
        return Links(*(value[begin:end] for value in vars(self).values()))


@njit(cache=True, nogil=True, inline="always")
def contradiction(off, fewer, more, further):
    """What a link costs whose two numbers have so many windings more between
    them than it says."""
    if off == 0:
        return 0.0
    if off < 0:
        return fewer * (1 - FAR * (off + 1))
    return more + further * (off - 1)


@njit(cache=True, nogil=True)
def _costs(one, two, windings, fewer, more, further, number):
    total = 0.0
    for k in range(len(one)):
        total += contradiction(number[two[k]] - number[one[k]] - windings[k],
                               fewer[k], more[k], further[k])
    return total


def cost(links, number):
    """The costs of all links that the numbers contradict."""
    return _costs(*vars(links).values(), number)


@njit(cache=True, parallel=True)
def _pull(one, two, windings, weight, block, turn, value, out):
    """Add to ``out`` how hard the links pull at their pieces when these are
    at ``value``. The blocks of one turn have no pieces in common and are
    worked on side by side."""
    for t in range(len(turn) - 1):
        for b in prange(turn[t], turn[t + 1]):
            for k in range(block[b], block[b + 1]):
                pull = weight[k] * (value[two[k]] - value[one[k]]
                                    - windings[k])
                out[one[k]] += pull
                out[two[k]] -= pull


@njit(cache=True, parallel=True)
def _solve(one, two, windings, weight, block, turn, start, tie, number,
           rounds):
    """Move ``number`` towards the least sum of squares, by conjugate
    gradients, each step divided by the weight on it. Returns the rounds."""
    count = len(start)
    links = one, two
    total = np.full(count, tie)
    for t in range(len(turn) - 1):
        for b in prange(turn[t], turn[t + 1]):
            for k in range(block[b], block[b + 1]):
                total[one[k]] += weight[k]
                total[two[k]] += weight[k]
    left = tie * start
    _pull(*links, windings, weight, block, turn, np.zeros(count), left)
    enough = 1e-10 * (left * left).sum()
    left = tie * (start - number)            # what is not yet balanced
    _pull(*links, windings, weight, block, turn, number, left)
    was = (left * left / total).sum()
    move, pushed = np.zeros(count), np.empty(count)
    still = np.zeros_like(windings)
    share = 0.0
    for n in range(rounds):
        for i in prange(count):
            move[i] = left[i] / total[i] + share * move[i]
            pushed[i] = -tie * move[i]
        _pull(*links, still, weight, block, turn, move, pushed)
        far = 0.0
        for i in prange(count):
            far -= move[i] * pushed[i]
        far = was / far
        now = rest = 0.0
        for i in prange(count):
            number[i] += far * move[i]
            left[i] += far * pushed[i]
            rest += left[i] * left[i]
            now += left[i] * left[i] / total[i]
        if rest < enough:
            return n + 1
        share, was = now / was, now
    return rounds


@njit(cache=True, parallel=True)
def _weigh(one, two, windings, fewer, more, further, number, power, out):
    """Weight of every link when it is off by as much as it is now."""
    for k in prange(len(one)):
        off = number[two[k]] - number[one[k]] - windings[k]
        out[k] = (fewer[k] if off < 0 else max(more[k], 0.1 * fewer[k])) \
            / np.hypot(1, off / SOFT) ** power


def pulled(links, block, turn, start):
    """Whole numbers near the least costs, from numbers to start from."""
    start = np.asarray(start, float)
    number = start.copy()
    weight = np.empty(len(links), np.float32)

    def settle(power, start, tie):
        _weigh(*vars(links).values(), number, power, weight)
        _solve(links.one, links.two, links.windings, weight, block, turn,
               start, tie, number, ROUNDS)

    settle(0, start, TIE)
    for power in WEIGHINGS:
        settle(power, start, TIE)
    # The part of a winding by which most numbers miss a whole one.
    number -= np.angle(np.exp(2j * np.pi * number).sum()) / (2 * np.pi)
    for tie in WHOLE:
        settle(WEIGHINGS[-1], np.rint(number), tie)
    return np.rint(number).astype(np.int32)
