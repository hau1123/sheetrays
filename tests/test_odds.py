"""The odds of every number of windings, and the links made of them."""

import numpy as np

from sheetrays import odds


def test_shares_add_up():
    assert np.allclose(np.sum(odds.GAPS, 1), 1, atol=2e-3)
    assert np.allclose(np.sum(odds.STEPS, 2), 1, atol=2e-3)


def test_papyrus_and_the_way_side_by_side_tell_a_missed_sheet():
    papyrus = np.array([1, 1, 3.5, 3.5])
    windings, fewer, more, further = odds.asked(
        odds.in_gaps(papyrus, np.array([3, 300, 3, 300])))
    # What goes on for long is one winding, however much lies in between.
    assert windings[0] == windings[1] == windings[3] == 1 and windings[2] >= 2
    assert more[0] < more[3] < more[1]
    assert (fewer > 0).all() and (further >= 0.2 * more).all()
    assert max(fewer.max(), more.max(), further.max()) <= odds.MOST


def test_a_step_that_all_rays_agree_on_is_hard_to_contradict():
    counted, support = np.array([1, 1, 2, 5]), np.array([1, 0.5, 1, 0.5])
    likely = odds.on_steps(counted, support)
    assert likely.shape == (4, 10)
    assert np.allclose(np.exp(likely).sum(1), 1, atol=2e-3)
    windings, fewer, more, _ = odds.asked(likely)
    assert (windings == counted).all()
    assert more[0] > 2 * more[1] and fewer[0] > 3 * fewer[2]
    # With much papyrus on the way it is easier to believe in more windings.
    heavy = odds.asked(odds.on_steps(counted, support, np.full(4, 4.0)))
    assert heavy[2][0] < more[0] and heavy[2][1] < more[1] / 2
    assert odds.asked(odds.on_steps(counted, support, np.full(4, 9.0))
                      )[0][1] >= 2


def test_nothing_known_makes_no_links():
    windings, *costs = odds.asked(odds.in_gaps(np.empty(0), np.empty(0)))
    assert len(windings) == 0 and all(len(c) == 0 for c in costs)
    assert len(odds.asked(odds.on_steps([], []))[0]) == 0
