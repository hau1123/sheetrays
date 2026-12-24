"""Whole sections of scrolls with every strand coloured by its winding.

    python figures.py KIT... --out overview.jpg
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sheetrays import numbering
from sheetrays.volume import Volume

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
#: Levels cycle through these, so that neighbours always differ.
COLOURS = ((255, 214, 10), (0, 200, 255), (255, 92, 138), (120, 230, 90))
SENSE = (255, 255, 255)
#: Colours along the windings: where, from the umbilicus to the last, and rgb.
RAINBOW = np.array([(0, 140, 90, 255), (0.17, 60, 130, 255),
                    (0.33, 0, 205, 230), (0.5, 60, 225, 110),
                    (0.67, 215, 225, 40), (0.83, 255, 150, 30),
                    (1, 255, 70, 70)], float)


def grey(plane, zoom=1):
    """A CT plane as an enlarged RGB image."""
    inside = plane[plane > 0]
    a, b = np.percentile(inside, (2, 99.5)) if len(inside) else (0, 1)
    value = np.clip((plane.astype(np.float32) - a) / max(b - a, 1), 0, 1)
    height, width = plane.shape
    return Image.fromarray((value ** 0.8 * 235).astype(np.uint8)).resize(
        (width * zoom, height * zoom), Image.BICUBIC).convert("RGB")


def caption(image, text, size=20):
    pen = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, size)
    box = pen.textbbox((0, 0), text, font=font)
    pen.rectangle([0, 0, box[2] + 16, box[3] + 12], fill=(0, 0, 0))
    pen.text((8, 5), text, fill=(255, 255, 255), font=font)
    return image


def draw(image, rays, z, corner, zoom, *, reach=10, dot=3.2, line=True):
    """Rays near the plane: a dot per crossing, coloured by its level."""
    pen = ImageDraw.Draw(image)
    for r in range(len(rays)):
        a, b = rays.offset[r:r + 2]
        at = rays.origin[r] + rays.crossing[a:b, None] * rays.step[r]
        near = abs(at[:, 0] - z) <= reach
        xy = ((at[:, :0:-1] - np.array(corner)[::-1]) + 0.5) * zoom
        for i in range(len(at)):
            if line and i and near[i] and near[i - 1]:
                pen.line([tuple(xy[i - 1]), tuple(xy[i])],
                         fill=(255, 255, 255), width=1)
        for i in np.flatnonzero(near):
            x, y = xy[i]
            pen.ellipse([x - dot, y - dot, x + dot, y + dot],
                        fill=COLOURS[rays.level[a + i] % len(COLOURS)])
    return image


def turn_mark(pen, at, sense, size):
    """A small spiral with an arrow head that turns outward like the scroll."""
    t = np.linspace(0, 1.75, 90)
    angle = sense * 2 * np.pi * t
    radius = size * (0.25 + 0.75 * t / t[-1])
    line = np.stack([at[1] + radius * np.cos(angle),
                     at[0] + radius * np.sin(angle)], 1)
    width = max(2, round(size / 12))
    pen.line([tuple(p) for p in line], fill=SENSE, width=width, joint="curve")
    ahead = line[-1] - line[-5]
    ahead /= np.linalg.norm(ahead)
    side = np.array([-ahead[1], ahead[0]])
    tip = line[-1] + ahead * size * 0.35
    pen.polygon([tuple(tip), tuple(line[-1] + side * size * 0.2),
                 tuple(line[-1] - side * size * 0.2)], fill=SENSE)


def colour(winding, last):
    """From violet at the umbilicus to red at the last winding. Every other
    one is darker, so that neighbours can be told apart."""
    at = np.clip(np.asarray(winding, float) / last, 0, 1)
    return (np.stack([np.interp(at, RAINBOW[:, 0], c) for c
                      in RAINBOW[:, 1:].T], -1)
            * (1 - 0.35 * (np.asarray(winding) % 2))[..., None]).astype(int)


def section(folder, side, z=None, window=None, scan=False):
    """The numbered strands of a kit in one of their planes: all of them, or
    a ``window`` (y, x, width) in voxels of the fitted volume."""
    facts = json.loads((folder / "facts.json").read_text())
    points, offset, winding = numbering.load(folder / "strands.npz")
    first = points[offset[:-1]]
    heights = np.unique(first[:, 0])
    if z is None:
        z = (heights[0] + heights[-1]) / 2
    # Where the volumes are tilted against each other a plane is not one z.
    middle = np.median(first[abs(first[:, 0] - z) < 40], 0)
    off = first[:, 0] - z
    rise = np.median(np.diff(heights)) if len(heights) < 1000 else 24
    here = np.flatnonzero(abs(off) <= rise / 2)
    z = int(np.median(first[here, 0]))
    if window is None:
        shown = np.concatenate([points[offset[k]:offset[k + 1], 1:]
                                for k in here])
        low, high = shown.min(0), shown.max(0)
        width = float((high - low).max()) * 1.04
        low = (low + high - width) / 2
    else:
        low, width = np.array(window[:2], float), window[2]
    big = 2 * side
    zoom = big / width
    image = Image.new("RGB", (big, big))
    if scan:
        volume, level = facts["fitted_volume"].rsplit("/", 1)
        finer = max(int(np.log2(max(1 / zoom, 1))), 0)
        size = int(np.ceil(width / 2 ** finer))
        corner = (low / 2 ** finer).astype(int)
        height = int(z / 2 ** finer)
        plane = Volume(f"{volume}/{int(level) + finer}").read(
            np.r_[height, corner], np.r_[height + 1, corner + size])[0]
        image = grey(plane).resize((big, big), Image.BICUBIC)
    pen = ImageDraw.Draw(image)
    shade = colour(winding, max(facts["num_windings"], 1))
    for k in here:
        line = (points[offset[k]:offset[k + 1], :0:-1] - low[::-1]
                + 0.5) * zoom
        if (line.max(0) < 0).any() or (line.min(0) > big).any():
            continue
        pen.line([tuple(p) for p in line], fill=tuple(shade[k]),
                 width=max(2, round(3 * zoom)) if window is None
                 else max(3, round(1.2 * zoom)), joint="curve")
    image = image.resize((side, side), Image.LANCZOS)
    return image, z, low, width


def overview(folder, side):
    """The section half way up a scroll."""
    facts = json.loads((folder / "facts.json").read_text())
    image, *_ = section(folder, side)
    sense = facts["spiral_outward_sense"]
    if sense:
        turn_mark(ImageDraw.Draw(image), (side * 0.93, side * 0.93),
                  1 if sense == "CW" else -1, side * 0.045)
    name = folder.name.replace("PHerc", "PHerc. ").replace("Paris", "Paris ")
    return caption(image, f"{name}   {facts['num_windings']} windings")


def sheet_of(tiles, columns, gap=6):
    side = tiles[0].width
    rows = -(-len(tiles) // columns)
    across = min(columns, len(tiles))
    out = Image.new("RGB", (across * (side + gap) - gap,
                            rows * (side + gap) - gap), (255, 255, 255))
    for n, tile in enumerate(tiles):
        out.paste(tile, ((n % columns) * (side + gap),
                         (n // columns) * (side + gap)))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kits", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--side", type=int, default=600)
    a = parser.parse_args()
    with ThreadPoolExecutor(4) as pool:
        made = list(pool.map(lambda kit: overview(kit, a.side), a.kits))
    sheet_of(made, a.columns).save(a.out, quality=88)
