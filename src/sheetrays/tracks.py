"""Surface tracks: lines along the sheets that keep a spiral on them.

Rays say how many windings lie between two places; where the sheets run they
do not say. villa's fitter takes that from *tracks*, lines that stay on one
sheet each. Its own extraction needs a GPU to be quick. Here the sheets are
thinned to strands in planes across the scroll and along it, one track from
one branch point to the next, and saved in the same format.
"""

from __future__ import annotations

import dbm
import pickle
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from .turns import strands_of
from .volume import Volume

#: Voxels between two planes across the scroll, and between two along it.
ACROSS, ALONG = 16, 64
KEYS = "h", "vy", "vx"


def tracks_in(plane, axis, corner):
    """Tracks in one plane of the surfaces across ``axis``, whose first pixel
    is the voxel ``corner``: a list of (n, 3) zyx."""
    # The rim of a plane holds no strand, so it gets another one.
    return [np.insert(line - 1, axis, 0, 1) + corner
            for line in strands_of(np.pad(plane, 1))]


def _planes(job):
    """Tracks of some planes that one row of chunks holds."""
    path, frame, axis, places, begin, end = job
    volume = Volume(path, threads=8)
    low, high, step = [begin, 0, 0], [end, *volume.shape[1:]], [1, 1, 1]
    low[axis], high[axis] = places[0], places[-1] + 1
    step[axis] = places.step
    box = np.moveaxis(volume.read(low, high, step), axis, 0) > 127
    out = []
    for at, plane in zip(places, box):
        low[axis] = at
        out.append([_moved(line, frame)
                    for line in tracks_in(plane, axis, low)])
    return out


def _moved(line, frame):
    line = np.rint(frame.points(line)).astype(np.int32)
    return line[np.r_[True, np.diff(line, axis=0).any(1)]]


def write(path, volume, frame, begin, end, workers):
    """Save the tracks between two heights in the format of villa's
    ``extract_surface_tracks.py``. Planes that are in the file already are
    left as they are. Returns the number of tracks and of their points."""
    jobs = []
    for axis, step in enumerate((ACROSS, ALONG, ALONG)):
        chunk = volume.chunks[axis]
        first, last = (begin, end) if axis == 0 else (0, volume.shape[axis])
        for row in range(first // chunk, -(-last // chunk)):
            start = max(first, first - (first - row * chunk) // step * step)
            places = range(start, min(last, (row + 1) * chunk), step)
            if places:
                jobs.append((axis, places))
    keys = [[f"{KEYS[axis]}:{at}".encode() for at in places]
            for axis, places in jobs]
    count = points = 0
    with (dbm.open(str(path), "c") as file,
          ProcessPoolExecutor(workers, get_context("spawn")) as pool):
        missing = [i for i, names in enumerate(keys)
                   if any(name not in file for name in names)]
        found = pool.map(_planes, [(volume.path, frame, *jobs[i], begin, end)
                                   for i in missing])
        for i, planes in zip(missing, found):
            for name, lines in zip(keys[i], planes):
                file[name] = pickle.dumps(lines)
        for name in sum(keys, []):
            lines = pickle.loads(file[name])
            count += len(lines)
            points += sum(map(len, lines))
    return count, points
