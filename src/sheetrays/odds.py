"""How likely is every number of windings between two strands?

Between two strands that lie side by side is one winding, unless sheets were
missed there. How often that happens depends on how far the two go on side by
side: a sheet that is not seen here is seen again further on, and then the two
are no longer neighbours. In the same way a ray that counts two sheets may
have missed one, or counted something that is none.

The scan tells more: a sheet that was missed still weighs. The laws here were
measured on two scrolls of which it is known how many windings there really
are (see evaluation/missed_sheets.py), and each counts half: on nine layers of
PHerc. Paris 4, windings 10 to 80 of its published full fit, and on 34 wraps
of PHerc. 0139 that people traced. Nothing in them depends on where in a
scroll one is.
"""

from __future__ import annotations

import numpy as np

#: Share of the gaps in which there are 0 to 5 windings, by the number of
#: places over which the gap goes on between the same two strands.
ON = 2.1, 6.1, 17.9, 49.9, 129, 454
GAPS = ((.0385, .4131, .3532, .1311, .0472, .0169),
        (.0190, .5991, .2978, .0638, .0159, .0044),
        (.0063, .6518, .2918, .0413, .0070, .0018),
        (.0032, .8144, .1621, .0175, .0023, .0006),
        (.0015, .9409, .0550, .0025, .0001, .0001),
        (.0002, .9877, .0119, .0002, .0001, .0001))
#: Share of the steps of rays with 2 windings fewer to 3 more than counted,
#: for counts of 1, of 2 and of more: where only part of the bundle sees so
#: many, and where at least WHOLE of it does.
WHOLE = 0.985
STEPS = (((.0001, .0108, .7825, .1761, .0260, .0046),
          (.0027, .3886, .4735, .0987, .0271, .0093),
          (.1289, .2778, .3268, .1593, .0721, .0353)),
         ((.0001, .0019, .9601, .0339, .0037, .0004),
          (.0015, .3810, .4703, .1332, .0122, .0017),
          (.0128, .1482, .7133, .1203, .0042, .0011)))
#: Across k windings lie in the middle a + b * k times as much papyrus as in a
#: gap that surely holds one, within a factor of exp(c) in two thirds of the
#: cases: a, b and c for gaps, and for steps of rays.
IN_GAPS, ON_STEPS = (0.69, 0.28, 0.38), (0.67, 0.28, 0.6)
#: As much for the width of a gap, where there is no scan.
WIDTH = 0.62, 0.2, 0.38
#: No evidence counts more than this, about one mistake in 3000.
MOST = 8.0


def _weighed(share, papyrus, law):
    """Logarithms of shares, given the papyrus on the way as well."""
    least, each, spread = law
    middle = np.log(least + each * np.arange(share.shape[1]))
    off = np.log(np.maximum(papyrus, 0.05))[:, None] - middle
    return share - off ** 2 / (2 * spread ** 2)


def in_gaps(papyrus, on, law=IN_GAPS):
    """How likely 0, 1, 2... windings lie in gaps: logarithms, a row for each
    gap. ``papyrus`` is what lies in it, and ``on`` over how many places it
    goes on."""
    at = np.interp(np.log(np.maximum(on, 1)), np.log(ON), np.arange(len(ON)))
    row = np.minimum(at.astype(int), len(ON) - 2)
    part = (at - row)[:, None]
    share = np.log(GAPS)
    return _weighed((1 - part) * share[row] + part * share[row + 1],
                    papyrus, law)


def on_steps(counted, support, papyrus=None):
    """As much for steps of rays, by the windings ``counted`` on them and the
    share of the bundle that saw as many."""
    counted = np.asarray(counted, int)
    row = np.log(STEPS)[(np.asarray(support) >= WHOLE).astype(int),
                        np.clip(counted, 1, 3) - 1]
    share = np.full((len(row), int(counted.max(initial=1)) + 5), -np.inf)
    for more in range(-2, 4):
        ok = counted + more >= 0
        share[np.flatnonzero(ok), counted[ok] + more] = row[ok, more + 2]
    return share if papyrus is None else _weighed(share, papyrus, ON_STEPS)


def asked(odds):
    """The most likely number of windings, but at least one, and what it costs
    to have fewer, to have one more, and for each one beyond that."""
    rows = np.arange(len(odds))
    last = odds.shape[1] - 1
    best = np.maximum(odds.argmax(1), 1) if len(odds) else rows
    here = odds[rows, best]
    costs = [np.clip(here - odds[rows, best - 1], 0.02, MOST)]
    costs.append(np.clip(here - odds[rows, np.minimum(best + 1, last)],
                         0.02, MOST))
    with np.errstate(invalid="ignore"):
        further = odds[rows, np.minimum(best + 1, last)] \
            - odds[rows, np.minimum(best + 2, last)]
    costs.append(np.clip(np.nan_to_num(further, nan=MOST),
                         0.2 * costs[1], MOST))
    return best, *costs
