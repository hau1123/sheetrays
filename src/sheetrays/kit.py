"""One pass over a scroll's surfaces for everything a spiral fit asks for."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from . import shell
from .rays import Rays, trace
from .strands import Strands, strands_in
from .turns import turn_of
from .volume import Volume

#: Side, in chunks, of the square of the volume that is worked on at a time.
TILE = 6
#: Voxels between two planes along the scroll in which sheets are thinned to
#: strands. Across it they are half as far apart as the middles of the rays.
ALONG = 64
#: Planes, and voxels between them, on which the turn of a scroll is read.
PLANES, RISE = 9, 6
#: Only this far from the umbilicus, in voxels.
REACH = 1000
#: Layers are added until the ways round conduct ENOUGH together (see
#: turns.sheets_per_turn); less than SETTLED does not tell the sense.
ENOUGH = 10.0
SETTLED = 1.0


def layers_of(volume, first=0, last=None, every=1):
    """Chunk layers whose middle lies in first <= z < last."""
    depth = volume.chunks[0]
    last = volume.shape[0] if last is None else last
    return [k for k in range(0, volume.shape[0] // depth, every)
            if first <= k * depth + depth // 2 < last]


def middle_of(volume, layer):
    """Height of the middle plane of a layer of chunks."""
    return layer * volume.chunks[0] + volume.chunks[0] // 2


def survey(volume, centre, layer, *, grid=96.0, planes=2, seed=0):
    """Rays of one layer of chunks, the outline in its middle plane, and
    strands in some planes across and along the scroll.

    The rays' middles lie on ``planes`` planes, ``grid`` voxels apart. Rays
    run mostly within the layer, so each chunk is fetched once.
    """
    chunk = np.array(volume.chunks)
    size = np.ceil(np.array(volume.shape) / chunk).astype(int)
    rng = np.random.default_rng([seed, layer])
    heights = layer * chunk[0] + (np.arange(planes) + 0.5) * chunk[0] / planes
    jitter = rng.uniform(0, grid, (planes, 2))
    corner = np.array([layer * chunk[0], 0, 0])
    extent = np.array([chunk[0], *volume.shape[1:]])
    # The planes that are thinned, by the axis across which they lie. One of
    # them is the middle plane.
    places = [corner[0] + np.arange(2 * planes) * chunk[0] // (2 * planes),
              *(np.arange(0, n, ALONG) for n in volume.shape[1:])]
    sheets = [np.zeros((len(p), *np.delete(extent, axis)), bool)
              for axis, p in enumerate(places)]
    volume.kept = {}
    rays = []
    for j in range(0, size[1], TILE):
        for i in range(0, size[2], TILE):
            low = np.array([layer, j - 1, i - 1]) * chunk
            high = np.array([layer + 1, j + TILE + 1, i + TILE + 1]) * chunk
            box = volume.read(low, high)
            if not box.any():
                continue
            own = np.array([layer, j, i]) * chunk
            stop = np.minimum(own + [1, TILE, TILE] * chunk, corner + extent)
            for axis, at in enumerate(places):
                here = np.flatnonzero((at >= own[axis]) & (at < stop[axis]))
                source = [slice(*p) for p in zip(own - low, stop - low)]
                source[axis] = at[here] - low[axis]
                target = [slice(*p) for p in zip(own - corner, stop - corner)]
                del target[axis]
                sheets[axis][(here, *target)] = np.moveaxis(
                    box[tuple(source)], axis, 0) > 127
            points = [(z, y, x) for z, shift in zip(heights, jitter)
                      for y in _between(j, chunk[1], grid, shift[0])
                      for x in _between(i, chunk[2], grid, shift[1])]
            rays.append(trace(box, low, np.array(points), centre))
    volume.kept = None
    middle = places[0][planes]
    radii = shell.outline(sheets[0][planes], centre(float(middle)))
    strands = []
    for axis, at in enumerate(places):
        for place, plane in zip(at, sheets[axis]):
            first = corner.copy()
            first[axis] = place
            strands.append(strands_in(plane, axis, first))
    return Rays.concatenate(rays), radii, Strands.concatenate(strands)


def _between(tile, chunk, grid, shift):
    first, last = tile * chunk, (tile + TILE) * chunk
    return np.arange(np.ceil((first - shift) / grid) * grid + shift, last,
                     grid)


def surveyed(volume, centre, layers, folder, **options):
    """:func:`survey` of many layers. Each is kept in a file in ``folder``, so
    that an interrupted run goes on where it stopped. Returns the files."""
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    files = [folder / f"layer_{layer:04d}.npz" for layer in layers]
    for n, (layer, file) in enumerate(zip(layers, files)):
        if not file.is_file():
            rays, radii, strands = survey(volume, centre, layer, **options)
            keep(file, rays, radii, strands)
            print(f"layer {n + 1} of {len(layers)}: {len(rays)} rays, "
                  f"{len(strands)} strands, {time.time() - started:.0f} s",
                  flush=True)
    return files


def keep(file, rays, radii, strands):
    """Save what :func:`survey` found in a layer."""
    part = file.with_suffix(".part.npz")
    # Steps along the strands instead of places, as they pack so much better.
    steps = np.diff(strands.points, axis=0, prepend=0).T
    np.savez_compressed(
        part, radii=radii, **vars(rays), strand_steps=steps,
        strand_offset=strands.offset, strand_axis=strands.axis)
    part.replace(file)


def kept(file):
    """What :func:`survey` found in a layer."""
    with np.load(file) as f:
        return (Rays(*(f[k] for k in Rays.__annotations__)), f["radii"],
                Strands(np.cumsum(f["strand_steps"], 1, np.int32).T,
                        f["strand_offset"], f["strand_axis"]))


def _turn_of_layer(job):
    """:func:`turns.turn_of` of the middle of one layer, in a process of its
    own."""
    surfaces, centre, layer = job
    volume = Volume(surfaces, threads=12)
    depth = volume.chunks[0]
    z = middle_of(volume, layer) + RISE * (np.arange(PLANES) - PLANES // 2)
    middle = centre(z.astype(float))
    low = np.floor(middle.mean(0)).astype(int) - REACH
    box = volume.read(np.r_[z[0], low], np.r_[z[-1] + 1, low + 2 * REACH + 1])
    return (layer, *turn_of(box[::RISE] > 127, middle - low))


def _evenly(layers):
    """The layers in an order in which any first few are spread evenly."""
    count = len(layers)
    bits = max(count - 1, 1).bit_length()
    order = (int(f"{k:0{bits}b}"[::-1], 2) for k in range(1 << bits))
    return [layers[k] for k in order if k < count]


def turn(volume, centre, layers, *, enough=ENOUGH, workers=None, folder=None):
    """Sheets further out per turn with rising angle atan2(y, x), pooled over
    layers, and a list of (layer, value, conductance). +1 is a scroll that the
    fitter calls CW, -1 one that it calls ACW.

    Layers are added until their ways round together conduct ``enough``. With
    a ``folder`` every layer's result is kept there, as in :func:`surveyed`.
    """
    kept = folder / "turn.json" if folder else None
    done = json.loads(kept.read_text()) if kept and kept.is_file() else {}
    order = _evenly(list(layers))
    rows = []
    workers = workers or min(os.cpu_count() or 1, 8)
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        for start in range(0, len(order), 8):
            batch = order[start:start + 8]
            jobs = [(volume.path, centre, k) for k in batch
                    if str(k) not in done]
            done |= {str(k): found for k, *found
                     in pool.map(_turn_of_layer, jobs)}
            if kept:
                kept.write_text(json.dumps(done))
            rows += [(k, *done[str(k)]) for k in batch]
            value, conducts = pooled(rows)
            print(f"turn after {len(rows)} layers: {value:+.2f} sheets, "
                  f"conductance {conducts:.1f}", flush=True)
            if conducts >= enough:
                break
    return value, sorted(rows)


def pooled(rows):
    """(mean of the values weighted by conductance, total conductance)."""
    good = np.array([r[1:] for r in rows if r[2] > 0]).reshape(-1, 2)
    if len(good) == 0:
        return float("nan"), 0.0
    total = float(good[:, 1].sum())
    return float(good[:, 0] @ good[:, 1]) / total, total


def sense_of(rows):
    """"CW" or "ACW", or None where the layers do not settle it."""
    value, conducts = pooled(rows)
    if conducts < SETTLED or abs(value) < 0.5:
        return None
    return "CW" if value > 0 else "ACW"


def settled(sense, downward, left_handed):
    """Join the sense seen in the surfaces with what the catalogue says of
    the volume: (sense, z runs from top to bottom, left-handed axes, whether
    surfaces and catalogue agree). Every scroll shows the same spiral from its
    top, so the last two fix the sense, and the sense fixes one of them when
    the other is known."""
    if downward is not None and left_handed is not None:
        known = "CW" if downward == left_handed else "ACW"
        return known, downward, left_handed, sense in (None, known)
    if sense is not None and left_handed is not None:
        downward = left_handed if sense == "CW" else not left_handed
    elif sense is not None and downward is not None:
        left_handed = downward if sense == "CW" else not downward
    return sense, downward, left_handed, True
