"""A map of a scroll's windings, drawn from its rays and strands alone.

How many windings lie between the umbilicus and a place is a function of the
place that grows evenly across the sheets and stays the same along them. Rays
say how fast it grows, strands (sheets thinned to lines in a plane) where it
stays the same. The map is the function that agrees best with all of them. It
knows how many windings a place is from the umbilicus to about two, wherever
the surfaces are good, which no single ray and no single strand does.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import bmat, coo_matrix, diags, kron
from scipy.sparse.linalg import LinearOperator, cg, splu

from .frame import Frame, Umbilicus

#: The map has a value at every so many angles and voxels of radius.
ANGLES, RING = 120, 24.0
#: Weight of a voxel of strand, with a voxel of ray as 1.
STRAND = 4.0
#: A ray stands upright on the sheets this near its middle, in voxels.
UPRIGHT = 60.0
#: Weights of an even spacing: against holes in the data, and against ripples
#: that the coarse grid cannot tell from a slope.
EVEN, RIPPLE = 1.0, 0.02
#: Angles and rings between the nodes of the grid that solves the map roughly.
COARSE = 10, 8


def _frame(points, centre):
    """Radius and angle of places about the umbilicus, and the vectors that
    turn a direction (zyx) there into (up along the umbilicus, outward, on
    round)."""
    z = points[:, 0]
    off = points[:, 1:] - centre(z)
    radius = np.linalg.norm(off, axis=1)
    outward = off / np.maximum(radius, 1e-9)[:, None]
    round_ = np.stack([outward[:, 1], -outward[:, 0]], 1)
    lean = (centre(z + 50) - centre(z - 50)) / 100
    axes = np.zeros((len(z), 3, 3))
    axes[:, 0, 0] = 1
    axes[:, 1, 1:], axes[:, 2, 1:] = outward, round_
    axes[:, 1, 0] = -(lean * outward).sum(1)
    axes[:, 2, 0] = -(lean * round_).sum(1)
    return radius, np.arctan2(off[:, 0], off[:, 1]), axes


def _steps(rays):
    """Between every two neighbouring crossings of a ray: the place halfway,
    the ray's direction, the windings, the voxels, and how far the place is
    from the middle of the ray."""
    ray = np.repeat(np.arange(len(rays)), np.diff(rays.offset))
    i = np.flatnonzero(ray[1:] == ray[:-1])
    r = ray[i]
    depth = rays.crossing.astype(float)
    half = (depth[i] + depth[i + 1]) / 2
    first, last = rays.offset[:-1], rays.offset[1:] - 1
    middle = (depth[first] + depth[last]) / 2
    level = rays.level.astype(float)
    return (rays.origin[r] + half[:, None] * rays.step[r],
            rays.step[r].astype(float), level[i + 1] - level[i],
            depth[i + 1] - depth[i], half - middle[r])


class _Grid:
    """Nodes on planes, at angles (index + 1/2) and radii index * RING; cells
    between them. The slopes in the middle of a cell, from its corners."""

    def __init__(self, radius, sense):
        self.rings = int(np.ceil(radius / RING))
        self.cells = ANGLES * self.rings
        self.nodes = ANGLES * (self.rings + 1)
        a, b = (k.ravel() for k in np.indices((ANGLES, self.rings)))
        beside = (a + 1) % ANGLES
        corner = np.stack([self.node(a, b), self.node(beside, b),
                           self.node(a, b + 1), self.node(beside, b + 1)])
        self.arc = (b + 0.5) * RING * 2 * np.pi / ANGLES
        one, on = np.ones(self.cells), 1 / self.arc
        self.outward = self._slope(corner, [-one, -one, one, one], 2 * RING)
        self.round = self._slope(corner, [-on, on, -on, on], 2)
        self.mean = self._slope(corner, [one, one, one, one], 4)
        self.edge_out = self._slope(corner[[0, 2]], [-one, one], RING)
        self.edge_round = self._slope(corner[2:], [-on, on], 1)
        # Once round the umbilicus at one radius is one winding.
        self.lift = np.where(a == ANGLES - 1, sense, 0) * on

    def node(self, a, b):
        return a * (self.rings + 1) + b

    def _slope(self, corner, weight, over):
        cell = np.tile(np.arange(self.cells), len(corner))
        return coo_matrix(
            (np.concatenate(weight) / over, (cell, corner.ravel())),
            shape=(self.cells, self.nodes)).tocsr()

    def cell_of(self, radius, angle):
        """Index of the cell of each place, and whether it is on the grid."""
        a = np.floor((angle + np.pi) / (2 * np.pi) * ANGLES - 0.5)
        b = (radius / RING).astype(int)
        return (a.astype(int) % ANGLES * self.rings
                + np.minimum(b, self.rings - 1)), b < self.rings


def _filled(total, amount):
    """Mean value in every cell of a grid (plane, angle, ring) from the total
    and the amount of data there: its own where there are data, and otherwise
    that of the nearest cells with data."""
    out, have = np.zeros(total.shape), np.zeros(total.shape, bool)
    for wide in (1, 2, 4, 8, 20, 60):
        blur = [gaussian_filter(x, (wide / 2, wide, wide),
                                mode=("nearest", "wrap", "nearest"))
                for x in (total, amount)]
        new = (blur[1] > 4) & ~have
        out[new] = blur[0][new] / blur[1][new]
        have |= new
    return out


class WindingMap:
    """Windings between the umbilicus and any place of a scroll.

    Call it with (n, 3) zyx places in voxels of the surfaces, or of the volume
    that ``frame`` leads to.
    """

    def __init__(self, heights, value, sense, centre, frame=None):
        self.heights, self.value = np.asarray(heights, float), value
        self.sense, self.centre, self.frame = sense, centre, frame

    def save(self, file, frame, **more):
        np.savez_compressed(
            file, heights=self.heights, value=self.value.astype(np.float32),
            sense=self.sense, umbilicus=self.centre.line,
            surfaces_to_fit_zyx=frame.matrix, **more)

    @staticmethod
    def load(file):
        with np.load(file) as f:
            return WindingMap(f["heights"], f["value"], int(f["sense"]),
                              Umbilicus.along(f["umbilicus"]),
                              Frame(f["surfaces_to_fit_zyx"]))

    def _polar(self, points):
        """Height, angle in turns (0 to 1) and radius of places."""
        points = np.asarray(points, float)
        if self.frame:
            points = self.frame.inverse().points(points)
        off = points[:, 1:] - self.centre(points[:, 0])
        return (points[:, 0],
                (np.arctan2(off[:, 0], off[:, 1]) / (2 * np.pi) + 0.5) % 1,
                np.linalg.norm(off, axis=1))

    def __call__(self, points):
        if len(points) > 1 << 20:
            return np.concatenate([self(part) for part in np.array_split(
                points, -(-len(points) >> 20))])
        z, turn, radius = self._polar(points)
        plane = np.interp(z, self.heights, np.arange(len(self.heights)))
        ring = np.minimum(radius / RING, self.value.shape[2] - 1.001)
        place = np.array([plane, turn * ANGLES - 0.5, ring])
        low = np.floor(place).astype(int)
        part = place - low
        out = np.zeros(len(z))
        for corner in np.ndindex(2, 2, 2):
            k, a, b = low + np.array(corner)[:, None]
            weight = np.prod(np.where(np.array(corner)[:, None], part,
                                      1 - part), 0)
            out += weight * (
                self.value[np.minimum(k, len(self.heights) - 1), a % ANGLES, b]
                + self.sense * (a // ANGLES))
        return out

    def through(self, places, windings):
        """The map drawn through places whose windings are known better."""
        z, turn, radius = self._polar(places)
        shape = self.value.shape
        near = np.stack([
            np.interp(z, self.heights, np.arange(shape[0])),
            turn * ANGLES - 0.5, radius / RING])
        near = np.rint(near).astype(int)
        inside = near[2] < shape[2]
        near[1] %= ANGLES
        node = np.ravel_multi_index(near[:, inside], shape)
        off = (windings - self(places))[inside]
        total, amount = (np.bincount(node, w, self.value.size).reshape(shape)
                         for w in (off, np.ones(len(off))))
        return WindingMap(self.heights, self.value + _filled(total, amount),
                          self.sense, self.centre, self.frame)

    def between(self, one, two):
        """Windings from places out to others, the short way round."""
        turns = np.rint(self._polar(two)[1] - self._polar(one)[1])
        return self(two) - self(one) - self.sense * turns

    def radius(self, windings, angles):
        """Distance from the umbilicus at which so many windings are reached,
        for every plane and angle (and number of windings, if there are
        several); nan where the map ends before."""
        place = (np.asarray(angles) % (2 * np.pi) + np.pi) % (2 * np.pi) \
            / (2 * np.pi) * ANGLES - 0.5
        a = np.floor(place).astype(int)
        part = (place - a)[:, None]
        line = sum(weight * (self.value[:, b % ANGLES]
                             + self.sense * (b // ANGLES)[:, None])
                   for b, weight in ((a, 1 - part), (a + 1, part)))
        line = np.maximum.accumulate(line, axis=2)
        rings = RING * np.arange(line.shape[2])
        return np.array([[np.interp(windings, row, rings, right=np.nan)
                          for row in plane] for plane in line])


def winding_map(rays, strands, heights, centre, sense, radius):
    """The map of a scroll out to ``radius``, with a plane at each height.

    ``strands`` holds, for each of the ``heights``, the sheets in that plane
    as a list of (n, 2) lines of :meth:`strands.Strands.chords`; ``sense`` is
    what the number of windings gains on the way round at one radius with
    rising angle atan2(y, x): 1, -1, or 0 if that is not known.
    """
    grid = _Grid(radius, sense)
    heights = np.asarray(heights, float)
    planes, cells = len(heights), grid.cells
    gaps = max(planes - 1, 1)
    rise = np.diff(heights) if planes > 1 else np.ones(1)
    # A term is a sum of squares over the slopes (up, outward, on round) in
    # every cell; those outward and on round are taken on one plane, the one
    # up between that plane and its neighbour. weight[k, side]: the plane is
    # k + side, the gap is k. pull is what the slopes should be, times weight.
    weight = np.zeros((gaps, 2, 3, 3, cells))
    pull = np.zeros((gaps, 2, 3, cells))

    def add(gap, side, cell, size, vectors, count=None):
        def total(value):
            return np.bincount(gap * cells + cell, value,
                               gaps * cells).reshape(gaps, cells)
        for i in range(3):
            for j in range(i, 3):
                more = total(size * vectors[:, i] * vectors[:, j])
                weight[:, side, i, j] += more
                if i != j:
                    weight[:, side, j, i] += more
            if count is not None:
                pull[:, side, i] += total(count * vectors[:, i])

    # What the rays say.
    place, step, count, length, off = _steps(rays)
    r, angle, axes = _frame(place, centre)
    cell, inside = grid.cell_of(r, angle)
    inside &= (place[:, 0] > heights[0] - np.median(rise) / 2) \
        & (place[:, 0] < heights[-1] + np.median(rise) / 2)
    place, step, count, length, off, axes, cell = (
        x[inside] for x in (place, step, count, length, off, axes, cell))
    gap = np.clip(np.searchsorted(heights, place[:, 0], "right") - 1, 0,
                  gaps - 1)
    axes[:, 0] /= rise[gap, None]
    level = np.stack([0 * off, -step[:, 2], step[:, 1]], 1)
    level /= np.linalg.norm(level, axis=1, keepdims=True) + 1e-9
    upright = length * np.exp(-(off / UPRIGHT) ** 2)
    part = np.clip((place[:, 0] - heights[gap]) / rise[gap], 0, 1) \
        if planes > 1 else 0 * off
    for side, share in ((0, 1 - part), (1, part)):
        add(gap, side, cell, share * length,
            np.einsum("nij,nj->ni", axes, step), share * count)
        for v in (level, np.cross(step, level)):
            add(gap, side, cell, share * upright,
                np.einsum("nij,nj->ni", axes, v))
    lengths = np.bincount(gap * cells + cell, length, gaps * cells)
    counts = np.bincount(gap * cells + cell, count, gaps * cells)
    shape = (gaps, ANGLES, grid.rings)
    spacing = _filled(counts.reshape(shape), lengths.reshape(shape)) \
        .reshape(gaps, 1, cells)
    even = EVEN * np.maximum(grid.arc / RING, 1)
    for i, unit in enumerate((rise[:, None, None], 1, 1)):
        weight[:, :, i, i] += even / unit ** 2
    pull[:, :, 1] += even * spacing

    # What the strands say, on the planes themselves.
    for k, lines in enumerate(strands):
        if not lines:
            continue
        half, step = (np.pad(np.concatenate(p).astype(float), ((0, 0), (1, 0)))
                      for p in ([(a[1:] + a[:-1]) / 2 for a in lines],
                                [np.diff(a, axis=0) for a in lines]))
        half[:, 0] = heights[k]
        size = np.linalg.norm(step, axis=1)
        r, angle, axes = _frame(half, centre)
        cell, inside = grid.cell_of(r, angle)
        along = np.einsum("nij,nj->ni", axes, step)[inside] \
            / size[inside, None]
        gap = min(k, gaps - 1)
        add(np.full(inside.sum(), gap), k - gap, cell[inside],
            STRAND * size[inside], along)

    # Once round the umbilicus at one radius is a winding of its own.
    pull -= weight[:, :, :, 2] * grid.lift

    def product(left, m, right):
        return sum(left[i].T @ diags(m[i, j]) @ right[j]
                   for i in range(3) for j in range(3)
                   if left[i] is not None and right[j] is not None)

    up = grid.mean if planes > 1 else 0 * grid.mean
    slopes = [[(-up, grid.outward, grid.round), (up, None, None)],
              [(-up, None, None), (up, grid.outward, grid.round)]]
    first = grid.node(np.arange(ANGLES), 0)
    hold = np.zeros(grid.nodes)
    hold[first] = 1
    own = [diags(hold).tocsc() for _ in range(planes)]
    beside = []
    right = np.zeros((planes, grid.nodes))
    right[:, first] = sense * (np.arange(ANGLES) + 0.5) / ANGLES
    for g in range(gaps):
        for side in range(min(planes, 2)):
            m, wanted = weight[g, side], pull[g, side]
            for end in range(min(planes, 2)):
                slope = slopes[side][end]
                own[g + end] += product(slope, m, slope)
                for i in range(3):
                    if slope[i] is not None:
                        right[g + end] += slope[i].T @ wanted[i]
            ripple = RIPPLE * (m[1, 1] + m[2, 2])
            own[g + side] += \
                grid.edge_out.T @ diags(ripple) @ grid.edge_out \
                + grid.edge_round.T @ diags(ripple) @ grid.edge_round
            right[g + side] += \
                grid.edge_out.T @ (ripple * spacing[g, 0]) \
                - grid.edge_round.T @ (ripple * grid.lift)
        if planes > 1:
            beside.append(sum(product(*(slopes[side][0], weight[g, side],
                                        slopes[side][1]))
                              for side in range(2)).tocsr())
    return WindingMap(heights, _solved(own, beside, right).reshape(
        planes, ANGLES, -1), sense, centre)


def _coarse(size, step, closed):
    """Matrix that draws straight lines between every ``step``-th of so many
    values in a row, or in a ring."""
    at = np.arange(size) / step
    low = at.astype(int)
    count = size // step if closed else -(-(size - 1) // step) + 1
    high = (low + 1) % count if closed else np.minimum(low + 1, count - 1)
    return coo_matrix(
        (np.r_[1 - at + low, at - low],
         (np.tile(np.arange(size), 2), np.r_[low, high])),
        shape=(size, count)).tocsr()


def _solved(own, beside, right):
    """Solve for all planes, of which each is tied to the next by ``beside``.
    By conjugate gradients: every round solves each plane by itself, and the
    whole on a grid as coarse on the planes as the planes are far apart."""
    solvers = [splu(block.tocsc().astype(np.float32), "MMD_AT_PLUS_A",
                    diag_pivot_thresh=0, options={"SymmetricMode": True})
               for block in own]
    rings = right.shape[1] // ANGLES
    wide = kron(_coarse(ANGLES, COARSE[0], True),
                _coarse(rings, COARSE[1], False)).tocsr()
    small = [[None] * len(own) for _ in own]
    for k, block in enumerate(own):
        small[k][k] = wide.T @ block @ wide
    for k, block in enumerate(beside):
        small[k][k + 1] = wide.T @ block @ wide
        small[k + 1][k] = small[k][k + 1].T
    whole = splu(bmat(small).tocsc())

    def nearly(flat):
        force = flat.reshape(right.shape)
        shift = whole.solve((force @ wide).ravel()).reshape(len(own), -1)
        alone = [s.solve(b.astype(np.float32))
                 for s, b in zip(solvers, force)]
        return (np.array(alone) + shift @ wide.T).ravel()

    def together(flat):
        value = flat.reshape(right.shape)
        out = np.array([block @ v for block, v in zip(own, value)])
        for k, block in enumerate(beside):
            out[k] += block @ value[k + 1]
            out[k + 1] += block.T @ value[k]
        return out.ravel()

    size = (right.size, right.size)
    found, failed = cg(LinearOperator(size, together, dtype=float),
                       right.ravel(), rtol=1e-6, maxiter=300,
                       M=LinearOperator(size, nearly, dtype=float))
    if failed:
        print(f"the winding map is still rough after {failed} rounds")
    return found
