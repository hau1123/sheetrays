"""Windings laid flat where they cross a plane across the scroll, over the
scan, next to what fits of villa's spiral fitter give for the same place.

    python figure_section.py KIT Z Y X FIRST LAST --out section.jpg \\
        [--fits RUN ... --names "..." ...] [--traced] [--marked] [--published]

A surface that keeps to its sheet follows one bright line of papyrus all
along; one that does not cuts across. Colours tell the windings apart, and are
the same in all panels in the middle of the picture.
``--fits`` takes what fit_spiral.py leaves, or a folder of tifxyz surfaces
named after their windings (w082). For PHerc. 0139, ``--traced`` draws the
wraps that people traced in white into the first panel. For PHerc. Paris 4,
``--marked`` puts a white dot wherever people numbered a winding, one further
from dot to dot, and ``--published`` adds the full fit that the team published.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import paris4_data
import paris4_fit
import pherc0139_data as traces
from figure_fit import of_fit
from figures import COLOURS, caption, grey, sheet_of
from sheetrays.across import settled
from sheetrays.cli import opened
from sheetrays.frame import Umbilicus
from sheetrays.shell import read_tifxyz
from sheetrays.unroll import Unrolled
from sheetrays.volume import Volume
from sheetrays.windings import WindingMap
from villa_fit import Fit

#: Sections that are laid flat to both sides of the plane.
AROUND = 120


def crossing(grid, height):
    """Where the columns of a surface pass a height, or nan: (columns, yx)."""
    above = grid[..., 0] >= height
    step = (above[1:] != above[:-1]) & np.isfinite(
        grid[1:, :, 0] + grid[:-1, :, 0])
    row, column = step.argmax(0), np.arange(grid.shape[1])
    a, b = grid[row, column], grid[row + 1, column]
    place = a + ((height - a[:, :1]) / np.where(
        step.any(0), b[:, 0] - a[:, 0], np.nan)[:, None]) * (b - a)
    return place[:, 1:]


def marked(height):
    """Where people numbered windings of PHerc. Paris 4 at a height (y, x)."""
    lines = json.loads(paris4_data.get("relative_windings.json").read_text())
    return np.array([p["p"][1::-1] for line in lines["collections"].values()
                     for p in line["points"].values()
                     if p.get("wind_a") is not None
                     and abs(p["p"][2] - height) <= 1]).reshape(-1, 2)


def flat(kit, first, last, height):
    """Windings of a kit laid flat round about a height."""
    lines, windings, frame, renumbered, begin, end = opened(SimpleNamespace(
        kit=kit, z=(height - AROUND, height + AROUND)))
    surfaces = Volume(json.loads(
        (kit / "facts.json").read_text())["surfaces"])
    return {k: frame.points(settled(surfaces, Unrolled(
        lines, windings, k, k, begin, end, renumbered).points())[0])
        for k in range(first, last + 1)}


class Picture:
    """A piece of a plane of the scan to draw windings into, and dots (y, x)
    that go on top."""

    def __init__(self, volume, height, corner, side, zoom, dots=()):
        self.height, self.corner, self.side = height, corner, side
        self.zoom, self.dots = zoom, np.reshape(dots, (-1, 2))
        #: Where colours are the same in all panels: in the middle, or at the
        #: dot nearest to it.
        self.home = corner + side / 2
        if len(self.dots):
            self.home = self.dots[
                np.hypot(*(self.dots - self.home).T).argmin()]
        self.scan = grey(volume.read(
            np.r_[height, corner],
            np.r_[height + 1, corner + side])[0], zoom)

    def finished(self, image, name):
        pen, size = ImageDraw.Draw(image), self.zoom + 2
        for y, x in self.pixels(self.dots):
            pen.ellipse([x - size, y - size, x + size, y + size],
                        fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        return caption(image, name)

    def pixels(self, places):
        return (places - self.corner + 0.5) * self.zoom

    def lines(self, lines, name, colour=None):
        """Lines (y, x), each with its winding."""
        image = self.scan.copy()
        pen = ImageDraw.Draw(image)
        home = min(lines, default=(0, 0), key=lambda each: np.nanmin(
            np.hypot(*(each[0] - self.home).T), initial=np.inf))[1]
        for line, winding in lines:
            at = self.pixels(line)
            near = ((at > -50) & (at < image.width + 50)).all(1)
            for k in np.flatnonzero(near[1:] & near[:-1]):
                if abs(at[k + 1] - at[k]).max() < 25 * self.zoom:
                    pen.line([*at[k, ::-1], *at[k + 1, ::-1]],
                             width=self.zoom + 1,
                             fill=colour or COLOURS[(winding - home)
                                                    % len(COLOURS)])
        return self.finished(image, name)

    def surfaces(self, found, name, colour=None):
        """Surfaces by their winding."""
        return self.lines([(crossing(grid, self.height), winding)
                           for winding, grid in found.items()], name, colour)

    def fit(self, fit, name):
        """A fitted spiral: a line wherever its winding is whole."""
        fine = (np.arange(self.side * self.zoom) + 0.5) / self.zoom - 0.5
        y, x = np.meshgrid(*(fine[::2] + c for c in self.corner),
                           indexing="ij")
        winding = fit(np.c_[np.full(y.size, self.height), y.ravel(),
                            x.ravel()])[0].reshape(y.shape)
        home = int(np.rint(fit([[self.height, *self.home]])[0, 0]))
        whole = np.floor(winding)
        line = np.zeros(y.shape, int)
        for axis in (0, 1):
            step = np.diff(whole, axis=axis)
            real = (step != 0) & (abs(np.diff(winding, axis=axis)) < 0.5)
            here = [slice(None)] * 2
            here[axis] = slice(1, None)
            line[tuple(here)] = np.maximum(line[tuple(here)], np.where(
                real, np.maximum(whole[tuple(here)],
                                 whole[tuple(here)] - step), 0))
        line = ndimage.maximum_filter(line, 2).repeat(2, 0).repeat(2, 1)
        line = line[:len(fine), :len(fine)]
        image = np.array(self.scan)
        image[line > 0] = np.array(COLOURS)[
            (line[line > 0] - home) % len(COLOURS)]
        return self.finished(Image.fromarray(image), name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("place", type=int, nargs=3, metavar="ZYX")
    parser.add_argument("windings", type=int, nargs=2)
    parser.add_argument("--fits", type=Path, nargs="*", default=())
    parser.add_argument("--names", nargs="*", default=())
    for name in "--traced", "--marked", "--published":
        parser.add_argument(name, action="store_true")
    parser.add_argument("--side", type=int, default=300,
                        help="of the piece of the scan, in voxels")
    parser.add_argument("--zoom", type=int, default=3)
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    facts = json.loads((a.kit / "facts.json").read_text())
    height, corner = a.place[0], np.array(a.place[1:]) - a.side // 2
    picture = Picture(Volume(facts["fitted_volume"]), height, corner,
                      a.side, a.zoom, marked(height) if a.marked else ())
    name, found = f"scan, z {height}", {}
    if a.traced:
        frame = WindingMap.load(a.kit / "winding_map.npz").frame
        found = {k: frame.points(grid.astype(float))
                 for k, grid in traces.sheets().items()}
        name += ", with the wraps that people traced"
    if a.marked:
        name += ", with the windings that people counted"
    panels = [picture.surfaces(found, name, (255, 255, 255))]
    for name, run in zip(a.names, a.fits):
        if list(run.glob("*/checkpoint_fitted.ckpt")):
            panels.append(picture.fit(Fit(run, a.kit), name))
        elif windings := sorted(run.glob("w???*")):
            panels.append(picture.surfaces(
                {int(each.name[1:4]): read_tifxyz(each)
                 for each in windings}, name))
        else:
            parser.error(f"{run} holds neither a fit nor windings")
    if a.published:
        fit = paris4_fit.Fit(Umbilicus(a.kit / "umbilicus.json"))
        panels.append(picture.lines(of_fit(fit, height),
                                    "published full fit"))
    panels.append(picture.surfaces(flat(a.kit, *a.windings, height),
                                   "sheetrays, laid flat without a fit"))
    sheet_of(panels, a.columns, 8).save(a.out, quality=90)


if __name__ == "__main__":
    main()
