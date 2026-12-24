"""Find the outline of a scroll, and the surface of its last winding.

The spiral fitter pins its last winding to a surface round the scroll. The
outline will not do for that: where outer windings are lost it runs on an
inner one. So the outline, traced in planes a chunk apart round the largest
body of sheets, only tells how many windings there are. The surface is where
the winding map reaches that number, inside the scroll or beyond it.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
from numba import njit
from scipy.ndimage import binary_closing, label, median_filter

ANGLES = 720
TURN = 2 * np.pi * (np.arange(ANGLES) + 0.5) / ANGLES
#: Of the windings met along the outline, this percentile is taken for the
#: last one of the scroll.
LAST = 95
#: Voxels between the rows of the surface. The fitter ignores a shell whose
#: rows are 8 apart, if one of them falls on the edge of its window.
ROWS = 4
#: Side of the squares, in voxels, on which the body of sheets is found, and
#: the widest gap, in squares, that is still bridged.
COARSE = 8
BRIDGE = 6


def body(mask):
    """The largest connected body of sheets in a plane, in COARSE squares."""
    height, width = (n // COARSE * COARSE for n in mask.shape)
    squares = mask[:height, :width].reshape(
        height // COARSE, COARSE, width // COARSE, COARSE).any((1, 3))
    squares = np.pad(squares, BRIDGE)
    y, x = np.ogrid[-BRIDGE:BRIDGE + 1, -BRIDGE:BRIDGE + 1]
    closed = binary_closing(squares, y * y + x * x <= BRIDGE * BRIDGE)
    parts, count = label(closed)
    if count == 0:
        return None
    largest = np.bincount(parts.ravel())[1:].argmax() + 1
    return (parts == largest)[BRIDGE:-BRIDGE, BRIDGE:-BRIDGE]


@njit(cache=True)
def _outermost(inside, y, x, angles, scale):
    """Radius of the last square of the body on rays from (y, x)."""
    out = np.full(angles, np.nan)
    reach = int(np.hypot(inside.shape[0], inside.shape[1]))
    for k in range(angles):
        turn = 2 * np.pi * (k + 0.5) / angles
        dy, dx = np.sin(turn), np.cos(turn)
        for r in range(reach, 0, -1):
            i, j = int(np.rint(y + r * dy)), int(np.rint(x + r * dx))
            if (0 <= i < inside.shape[0] and 0 <= j < inside.shape[1]
                    and inside[i, j]):
                out[k] = r * scale
                break
    return out


def outline(mask, centre):
    """Radius of the scroll about ``centre`` (yx) for each of ANGLES angles."""
    inside = body(mask)
    if inside is None:
        return np.full(ANGLES, np.nan)
    y, x = (np.asarray(centre) + 0.5) / COARSE - 0.5
    return _outermost(inside, y, x, ANGLES, float(COARSE))


def last_winding(windings, outline, renumbered):
    """The number of the last winding, its radii (plane, angle) in the count of
    the fitter, and the windings met along the outline, given as radii too."""
    z = np.repeat(windings.heights, ANGLES)
    radius = np.asarray(outline).ravel()
    turn = np.tile(TURN, len(outline))
    places = np.stack([z, *(windings.centre(z) + radius[:, None]
                            * np.stack([np.sin(turn), np.cos(turn)], 1)).T], 1)
    shift = renumbered(places)
    met = windings(places) + shift
    last = int(np.percentile(met, LAST))
    # Our number of that winding, on this side of the umbilicus.
    radii = windings.radius(last - np.arange(2), TURN)
    return (last, np.where(shift.reshape(-1, ANGLES) == 0, *np.moveaxis(
        radii, 2, 0)), met.reshape(-1, ANGLES))


def smoothed(radii):
    """Radii (plane, angle) without outliers, and without gaps."""
    wide = np.concatenate([radii[:, -20:], radii, radii[:, :20]], 1)
    for row in wide:
        bad = np.isnan(row)
        if bad.any() and not bad.all():
            row[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad),
                                 row[~bad])
    good = ~np.isnan(wide).any(1)
    index = np.arange(len(wide))
    for column in wide.T:
        column[~good] = np.interp(index[~good], index[good], column[good])
    return median_filter(wide, (3, 9), mode="nearest")[:, 20:-20]


def surface(heights, radii, centre, begin, end, spacing=ROWS):
    """zyx grid (rows by z, columns by angle) of the shell from ``begin`` to
    ``end``."""
    z = np.arange(begin, end, spacing, dtype=float)
    radius = np.stack([np.interp(z, heights, column) for column in radii.T],
                      1)
    middle = centre(z)
    return np.stack([np.broadcast_to(z[:, None], radius.shape),
                     middle[:, :1] + radius * np.sin(TURN),
                     middle[:, 1:] + radius * np.cos(TURN)], -1)


def write_tifxyz(folder, grid, spacing, identity, **more):
    """Save a zyx grid, nan where there is no surface, the way villa's tools
    store surfaces. ``more`` goes into its description."""
    import tifffile

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # An eighth of a voxel is finer than the outline is known, and packs well.
    grid = (np.rint(grid * 8) / 8).astype(np.float32)
    across = np.nanmedian(np.linalg.norm(np.diff(grid, axis=1), axis=-1))
    points = grid.reshape(-1, 3)
    low, high = np.nanmin(points, 0), np.nanmax(points, 0)
    grid[np.isnan(grid).any(-1)] = -1
    for k, axis in enumerate("zyx"):
        tifffile.imwrite(folder / f"{axis}.tif", grid[..., k],
                         compression="zlib")
    (folder / "meta.json").write_text(json.dumps({
        "format": "tifxyz", "type": "seg", "uuid": identity,
        "scale": [1 / spacing, 1 / float(across)],
        "bbox": [low[::-1].tolist(), high[::-1].tolist()], **more}, indent=1)
        + "\n")


def identity_of(name, grid):
    """What villa's object store wants for an identity: here one that follows
    from what the surface is."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "sheetrays:" + name + ":"
                          + hashlib.sha1(grid.tobytes()).hexdigest()))


def read_tifxyz(folder):
    """The zyx grid of a surface that is stored that way; nan where there is
    none."""
    import tifffile

    grid = np.stack([tifffile.imread(Path(folder) / f"{axis}.tif")
                     for axis in "zyx"], -1).astype(float)
    grid[(grid == -1).all(-1)] = np.nan
    return grid
