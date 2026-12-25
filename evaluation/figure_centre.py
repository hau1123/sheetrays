"""Pictures of the centre lines that were found (centres.py comes first).

    python figure_centre.py all SCROLL... --out centres.jpg
    python figure_centre.py steps SCROLL HEIGHT --out centre.jpg

``all`` shows a section half way up of every scroll, in colours that say where
the outer faces of the sheets look, with the centre that was found and, where
there is one, the published one. ``steps`` shows how it is found.
"""

import argparse
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from figures import caption, grey, sheet_of
from PIL import Image, ImageDraw
from scipy.ndimage import zoom

from sheetrays import bucket, centre, faces
from sheetrays.around import slopes
from sheetrays.frame import Frame, Umbilicus
from sheetrays.volume import Volume

HERE = Path(__file__).parent
FOUND_IN, CACHE = HERE.parent / "umbilici", HERE / "cache" / "centres"
FOUND, DRAWN = (255, 255, 255), (255, 60, 60)


def colours(angle, sure):
    """Which way the outer face looks, as a colour; dark if not known."""
    phase = angle[..., None] + 2 * np.pi / 3 * np.array([0, -1, 1])
    return (np.clip(sure, 0, 1)[..., None]
            * (0.55 + 0.45 * np.cos(phase)) * 255).astype(np.uint8)


def rings(around, every=10):
    """Where the number of windings around passes a multiple of ``every``."""
    ring = np.floor((np.nanmax(around) - np.nan_to_num(around, nan=1e6))
                    / every)
    edge = (ring != np.roll(ring, 1, 0)) | (ring != np.roll(ring, 1, 1))
    return edge & ~np.isnan(around)


def mark(image, place, colour, size, cross=False):
    pen, (y, x) = ImageDraw.Draw(image), place
    if cross:
        for wide, shade in ((9, (0, 0, 0)), (5, colour)):
            for s in (1, -1):
                pen.line([x - size, y - s * size, x + size, y + s * size],
                         fill=shade, width=wide)
        return
    for wide, shade in ((9, (0, 0, 0)), (4, colour)):
        out = size + (wide - 4) / 2
        pen.ellipse([x - out, y - out, x + out, y + out], outline=shade,
                    width=wide)


def key(image, size):
    """A ring that says which colour stands for which direction."""
    y, x = np.mgrid[-size:size + 1, -size:size + 1]
    away = np.hypot(y, x)
    ring = colours(np.arctan2(y, x), (away > 0.6 * size) & (away <= size))
    at = 14, image.height - 2 * size - 15
    image.paste(Image.fromarray(ring), at)


def square(inside):
    """Corner and width of the square round what is shown, in cells."""
    low, high = (np.array([f(w) for w in np.nonzero(inside)], float)
                 for f in (np.min, np.max))
    width = (high - low).max() * 1.06 + 2
    return (low + high + 1 - width) / 2, width


class Window:
    """A square part of a section, drawn so many pixels wide."""

    def __init__(self, around, side):
        (self.y, self.x), self.width = square(~np.isnan(around))
        self.side = side

    def place(self, yx):
        """Of a point in pixels of the section."""
        cells = (np.asarray(yx) + 0.5) / faces.CELL
        return (cells - (self.y, self.x)) * self.side / self.width

    def image(self, values, smooth=True, finer=1):
        """From an image in cells, or ``finer`` to a cell."""
        box = np.array([self.x, self.y, self.x + self.width,
                        self.y + self.width]) * finer
        return Image.fromarray(values).transform(
            (self.side, self.side), Image.EXTENT, tuple(box),
            Image.BICUBIC if smooth else Image.NEAREST)


def wheel(section, window, lines=True):
    image = window.image(colours(section.angle, section.sure))
    if lines:
        fine = zoom(section.around, 4, order=1, grid_mode=True,
                    mode="nearest")
        ring = window.image((rings(fine) * 255).astype(np.uint8), finer=4)
        image.paste((235, 235, 235), mask=ring)
    return image


def tile(scroll, side):
    found = pickle.loads((CACHE / f"{scroll}.pickle").read_bytes())
    middle = found.line[:, 0].mean()
    k = int(np.argmin(abs(found.line[:, 0] - middle)))
    section = found.sections[k]
    window = Window(section.around, side)
    image = wheel(section, window)
    mark(image, window.place(found.line[k, 1:]), FOUND, side / 30)
    scan = bucket.drawn_in(str(FOUND_IN / f"{scroll}.json"))
    level = bucket.coarse(scroll, faces.PIXEL, scan)[2]
    drawn = [f for f in bucket.umbilici_of(scroll) if bucket.number(f) == scan]
    if drawn:
        line = Umbilicus(drawn[-1]).moved(Frame.scaled(2.0 ** -level))
        mark(image, window.place(line(found.line[k, 0])), DRAWN, side / 60,
             cross=True)
    name = scroll.replace("PHerc", "PHerc. ").replace("Paris", "Paris ")
    return caption(image, name, 26)


def steps(scroll, height, side):
    """One section: the scan, which way each cell of it seems to face, the
    same with its neighbourhood, and the windings that were counted."""
    found = pickle.loads((CACHE / f"{scroll}.pickle").read_bytes())
    k = int(np.argmin(abs(found.line[:, 0] - height)))
    section = found.sections[k]
    window = Window(section.around, side)
    surfaces, scan, *_ = bucket.coarse(
        scroll, faces.PIXEL, bucket.drawn_in(str(FOUND_IN / f"{scroll}.json")))
    surfaces, scan = Volume(surfaces), Volume(scan)
    depth = scan.chunks[0]
    low = int(section.height // depth * depth + depth / centre.PLANES / 2)
    box = ((low, 0, 0), (low + depth * 3 // 4 + 1, *scan.shape[1:]),
           (depth // centre.PLANES, 1, 1))
    sheets, planes = surfaces.read(*box) > 0, scan.read(*box)
    with ThreadPoolExecutor(4) as pool:
        sums = sum(pool.map(faces.sums_of, sheets, planes))
    inside = ~np.isnan(section.around)
    lean = np.arctan2(sums[faces.LEAN_Y], sums[faces.LEAN_X])
    alone = colours(lean, inside * (sums[faces.SEEN] > 3))
    known = slopes([sums], 0, centre.PLANES)
    side_ = np.sign(known.odds)
    joint = colours(np.arctan2(side_ * known.up, side_ * known.right),
                    inside * known.known * np.tanh(abs(known.odds) / 2))
    images = [window.image(np.asarray(grey(planes[1])), finer=faces.CELL),
              window.image(alone, smooth=False), window.image(joint),
              wheel(section, window)]
    mark(images[-1], window.place(found.line[k, 1:]), FOUND, side / 36)
    # Without the empty rows above and below, but for those of the captions.
    seen = np.flatnonzero(np.asarray(images[-1]).any((1, 2)))
    images = [image.crop((0, seen[0] - 60, side, seen[-1] + 20))
              for image in images]
    key(images[1], side // 16)
    for image, text in zip(images, (
            "1  the scan", "2  the brighter side of the sheets, cell by cell",
            "3  the same, over neighbourhoods",
            "4  windings counted: rings of 10, and the centre")):
        caption(image, text, 24)
    return images


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("all")
    one.add_argument("scrolls", nargs="+")
    one.add_argument("--columns", type=int, default=6)
    one = commands.add_parser("steps")
    one.add_argument("scroll")
    one.add_argument("height", type=float, help="in pixels of the sections")
    one.add_argument("--columns", type=int, default=2)
    for one in commands.choices.values():
        one.add_argument("--out", type=Path, required=True)
        one.add_argument("--side", type=int, default=480)
    a = parser.parse_args()
    if a.command == "all":
        images = [tile(scroll, a.side) for scroll in a.scrolls]
    else:
        images = steps(a.scroll, a.height, a.side)
    sheet_of(images, a.columns).save(a.out, quality=88)
