"""Count sheets along rays through a binary surface volume, and say how far
the surroundings agree with each count.

A ray is never read alone. It is the middle one of a bundle of parallel rays,
and each sheet that it crosses is followed from ray to ray over the bundle. A
ray on its own loses sheets, where two of them stick together or one has a
hole, far more often than it finds one too many. So the windings between two of
its crossings are the most that a fair share of the bundle sees between the
same two sheets. The *support* of the step from one crossing to the next is the
share of the bundle that sees exactly this number.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

#: Rays of a bundle along the sheets, in a plane across the scroll, and along
#: the scroll, and the distance between them in voxels.
WIDTH, HEIGHT = 49, 17
SPACING = 8.0
#: Share of the bundle that must see a number of sheets for it to be believed.
SHARE = 0.15
#: Least share of the bundle on which both sheets have to be found.
FOLLOWED = 0.05
#: A sheet closer than this many voxels to the next one may be a split-off part
#: of it, and does not make the number larger.
LEAST_GAP = 7.0
#: A crossing thicker than this many voxels is taken for sheets stuck together.
MAX_THICKNESS = 9
#: Largest depth change of one sheet between neighbouring rays of a bundle.
MAX_STEP = 8.0
#: Most crossings kept per ray.
MAX_CROSSINGS = 64
#: Crossings are compared over this many steps, each of at most so many sheets.
REACH, MOST = 3, 4


def axes_for(direction) -> np.ndarray:
    """Unit vectors (along the ray, across it, across it) for a direction."""
    t = np.asarray(direction, float)
    t = t / np.linalg.norm(t)
    s = np.array([0.0, -t[2], t[1]])
    if np.linalg.norm(s) < 1e-6:
        s = np.array([0.0, 1.0, 0.0])
    s = s / np.linalg.norm(s)
    return np.stack([t, s, np.cross(t, s)])


@njit(cache=True)
def _sample(volume, z, y, x):
    """The nearest voxel of a volume; 0 outside."""
    a, b, c = int(np.floor(z + 0.5)), int(np.floor(y + 0.5)), \
        int(np.floor(x + 0.5))
    if (a < 0 or b < 0 or c < 0 or a >= volume.shape[0]
            or b >= volume.shape[1] or c >= volume.shape[2]):
        return 0
    return volume[a, b, c]


@njit(cache=True)
def _crossings(volume, origin, axes, length, width, height, spacing,
               threshold):
    """Runs of mask on every ray of the bundle: (offset per ray, centre,
    thickness)."""
    rays = width * height
    offset = np.zeros(rays + 1, np.int32)
    centre = np.empty(rays * MAX_CROSSINGS, np.float32)
    thickness = np.empty(rays * MAX_CROSSINGS, np.float32)
    n = 0
    t, s, w = axes[0], axes[1], axes[2]
    for j in range(height):
        for i in range(width):
            a = (i - (width - 1) / 2) * spacing
            b = (j - (height - 1) / 2) * spacing
            z = origin[0] + a * s[0] + b * w[0]
            y = origin[1] + a * s[1] + b * w[1]
            x = origin[2] + a * s[2] + b * w[2]
            start, first = -1, n
            for k in range(length + 1):
                inside = k < length and _sample(
                    volume, z + k * t[0], y + k * t[1], x + k * t[2]
                ) > threshold
                if inside:
                    if start < 0:
                        start = k
                elif start >= 0:
                    if n - first < MAX_CROSSINGS:
                        centre[n] = (start + k - 1) / 2
                        thickness[n] = k - start
                        n += 1
                    start = -1
            offset[j * width + i + 1] = n
    return offset, centre[:n].copy(), thickness[:n].copy()


@njit(cache=True)
def _goes_on(volume, origin, axes, a, b, t, a2, b2, t2, threshold):
    """Whether the mask goes on from depth t of the ray at (a, b) voxels from
    the middle one to depth t2 of the ray at (a2, b2)."""
    inside = 0
    for part in (0.25, 0.5, 0.75):
        u = t + part * (t2 - t)
        v = a + part * (a2 - a)
        w = b + part * (b2 - b)
        inside += _sample(
            volume,
            origin[0] + u * axes[0, 0] + v * axes[1, 0] + w * axes[2, 0],
            origin[1] + u * axes[0, 1] + v * axes[1, 1] + w * axes[2, 1],
            origin[2] + u * axes[0, 2] + v * axes[1, 2] + w * axes[2, 2]
        ) > threshold
    return inside >= 2


@njit(cache=True)
def _follow(volume, origin, axes, width, height, spacing, threshold,
            offset, centre, thickness):
    """Neighbour table: the crossing of the same sheet on the four rays next
    to each crossing's ray, or -1. Links are mutual nearest crossings with
    mask between them; crossings of stuck sheets get none."""
    link = -np.ones((len(centre), 4), np.int32)
    for j in range(height):
        for i in range(width):
            ray = j * width + i
            a = (i - (width - 1) / 2) * spacing
            b = (j - (height - 1) / 2) * spacing
            for d in range(2):
                i2, j2 = i + (d == 0), j + (d == 1)
                if i2 >= width or j2 >= height:
                    continue
                other = j2 * width + i2
                for p in range(offset[ray], offset[ray + 1]):
                    if thickness[p] > MAX_THICKNESS:
                        continue
                    best, distance = -1, MAX_STEP + 1e-3
                    for q in range(offset[other], offset[other + 1]):
                        e = abs(centre[q] - centre[p])
                        if thickness[q] <= MAX_THICKNESS and e < distance:
                            best, distance = q, e
                    if best < 0:
                        continue
                    mutual = True
                    for q in (p - 1, p + 1):
                        if (offset[ray] <= q < offset[ray + 1]
                                and thickness[q] <= MAX_THICKNESS
                                and abs(centre[q] - centre[best]) < distance):
                            mutual = False
                    if mutual and _goes_on(
                            volume, origin, axes, a, b, centre[p],
                            a + (d == 0) * spacing, b + (d == 1) * spacing,
                            centre[best], threshold):
                        link[p, 2 * d] = best
                        link[best, 2 * d + 1] = p
    return link


@njit(cache=True)
def _spread(width, height, link, crossing):
    """The sheet through a crossing of the middle ray: its crossing on each
    ray of the bundle that it can be followed to, or -1."""
    sheet = -np.ones((height, width), np.int32)
    queue = np.empty((width * height, 2), np.int32)
    sheet[height // 2, width // 2] = crossing
    queue[0, 0], queue[0, 1] = height // 2, width // 2
    head, tail = 0, 1
    while head < tail:
        j, i = queue[head, 0], queue[head, 1]
        head += 1
        here = sheet[j, i]
        for d in range(4):
            there = link[here, d]
            if there < 0:
                continue
            j2 = j + (1 if d == 2 else -1 if d == 3 else 0)
            i2 = i + (1 if d == 0 else -1 if d == 1 else 0)
            if sheet[j2, i2] < 0:
                sheet[j2, i2] = there
                queue[tail, 0], queue[tail, 1] = j2, i2
                tail += 1
    return sheet


@njit(cache=True)
def _apart(centre, inner, outer):
    """Sheets from one crossing of a ray to another, the last one included."""
    if outer <= inner:
        return 0
    number, last = 1, centre[inner]
    for p in range(inner + 1, outer):
        if (centre[p] - last >= LEAST_GAP
                and centre[outer] - centre[p] >= LEAST_GAP):
            number += 1
            last = centre[p]
    return number


@njit(cache=True)
def _seen(sheets, centre):
    """[p, k, m]: rays that see crossings p and p + k + 1 of the middle ray m
    sheets apart."""
    n = len(sheets)
    seen = np.zeros((n, REACH, REACH * MOST + 1), np.int32)
    for p in range(n):
        for k in range(min(REACH, n - 1 - p)):
            for inner, outer in zip(sheets[p].flat, sheets[p + k + 1].flat):
                if inner >= 0 and outer >= 0:
                    seen[p, k, min(_apart(centre, inner, outer),
                                   REACH * MOST)] += 1
    return seen


@njit(cache=True)
def _steps(seen, rays):
    """Windings from each crossing to the next: those that agree best with
    what the bundle sees over one, two and three steps."""
    n = len(seen) - 1
    number = np.zeros((n, REACH))
    weight = np.zeros((n, REACH))
    for p in range(n):
        for k in range(REACH):
            both = seen[p, k].sum()
            if both > FOLLOWED * rays:
                m = REACH * MOST
                reached = seen[p, k, m]
                while reached < SHARE * both:
                    m -= 1
                    reached += seen[p, k, m]
                number[p, k], weight[p, k] = max(m, k + 1), both
    # Dynamic programming over the last two steps, both counted from 0. Of
    # equally good answers the one with the fewest windings is taken.
    cost = np.full((MOST, MOST), np.inf)
    cost[0, 0] = 0
    came = np.zeros((n, MOST, MOST), np.int64)
    for p in range(n):
        new = np.full((MOST, MOST), np.inf)
        for a in range(MOST):
            for b in range(MOST):
                for c in range(MOST):
                    total = cost[a, b] + c
                    total += weight[p, 0] * abs(c + 1 - number[p, 0])
                    if p > 0:
                        total += weight[p - 1, 1] * abs(
                            b + c + 2 - number[p - 1, 1])
                    if p > 1:
                        total += weight[p - 2, 2] * abs(
                            a + b + c + 3 - number[p - 2, 2])
                    if total < new[b, c]:
                        new[b, c] = total
                        came[p, b, c] = a
        cost = new
    steps = np.ones(n, np.int32)
    last = int(np.argmin(cost))
    a, b = last // MOST, last % MOST
    for p in range(n - 1, -1, -1):
        steps[p] = b + 1
        a, b = came[p, a, b], a
    return steps


@njit(cache=True)
def _middle_ray(volume, origin, axes, length, width, height, spacing,
                threshold):
    offset, centre, thickness = _crossings(
        volume, origin, axes, length, width, height, spacing, threshold)
    ray = height // 2 * width + width // 2
    link = _follow(volume, origin, axes, width, height, spacing, threshold,
                   offset, centre, thickness)
    sheets = np.empty((offset[ray + 1] - offset[ray], height, width), np.int32)
    n = 0
    for p in range(offset[ray], offset[ray + 1]):
        sheets[n] = _spread(width, height, link, p)
        if (thickness[p] <= MAX_THICKNESS
                and (sheets[n] >= 0).sum() > FOLLOWED * width * height):
            n += 1
    sheets = sheets[:n]
    depth = np.empty(n, np.float32)
    for p in range(n):
        depth[p] = centre[sheets[p, height // 2, width // 2]]
    level = np.zeros(n, np.int32)
    support = np.zeros(n, np.float32)
    if n >= 2:
        seen = _seen(sheets, centre)
        steps = _steps(seen, width * height)
        for p in range(n - 1):
            level[p + 1] = level[p] + steps[p]
            both = seen[p, 0].sum()
            if both > FOLLOWED * width * height:
                support[p] = seen[p, 0, steps[p]] / both
    return depth, level, support


@njit(cache=True, parallel=True)
def count_rays(volume, origins, axes, lengths, width=WIDTH, height=HEIGHT,
               spacing=SPACING, threshold=127.0):
    """Crossings of many rays through one box of the surface volume.

    ``origins`` (n, 3) are positions in the box's voxel grid, ``axes``
    (n, 3, 3) come from :func:`axes_for`, ``lengths`` (n,) are in voxels.
    Returns the number of crossings per ray and, each (n, MAX_CROSSINGS),
    their depths, their winding levels counted from the first, and the support
    of the step to the next one.
    """
    n = len(origins)
    number = np.zeros(n, np.int32)
    depth = np.full((n, MAX_CROSSINGS), np.nan, np.float32)
    level = np.zeros((n, MAX_CROSSINGS), np.int32)
    support = np.zeros((n, MAX_CROSSINGS), np.float32)
    for r in prange(n):
        c, v, s = _middle_ray(volume, origins[r], axes[r], int(lengths[r]),
                              width, height, spacing, threshold)
        number[r] = len(c)
        depth[r, :len(c)] = c
        level[r, :len(c)] = v
        support[r, :len(c)] = s
    return number, depth, level, support


def level_at(t: float, depth: np.ndarray, level: np.ndarray) -> float:
    """Winding level of a ray at depth ``t``, linear between crossings, or nan
    outside the ray's crossings."""
    if len(depth) < 2 or t < depth[0] - 1.5 or t > depth[-1] + 1.5:
        return float("nan")
    return float(np.interp(t, depth, level))
