"""Command line: number the windings of a scroll and put them to use."""

from __future__ import annotations

import argparse
import json
import os
from itertools import zip_longest
from pathlib import Path

import numpy as np
import tifffile

from . import (__version__, bucket, centre, kit, numbering, shell, spiral,
               store, tracks)
from .across import evenly, settled
from .count import HEIGHT, SHARE, SPACING, WIDTH
from .faces import PIXEL
from .flatten import evened
from .frame import Frame
from .gaps import Scan
from .layers import cut as cut_layers
from .paint import paint
from .rays import HALF, Rays
from .source import Source
from .unroll import SPACING as STEP, Unrolled
from .volume import Volume
from .web import load
from .windings import WindingMap, winding_map

#: The winding map reaches this many times as far as the scroll does: windings
#: that it lost on one side lay beyond its outline there.
ROOM = 1.35
#: Strands this many times as far out as the outline are not of the scroll.
BEYOND = 1.05
#: A place is on the sheet that is nearest to it, if that is so near.
NEAR = 40
#: Patches are cut from slabs of the scroll that are so many voxels high.
SLAB = 960
#: A centre line is to be looked at with care if fewer than so many of 100
#: sheets face away from it.
TRUSTED = 80


def build(a):
    if a.scroll and not (a.surfaces or a.umbilicus):
        a.umbilicus = centre_for(a.scroll, a.out)
    source = Source(a.scroll, a.surfaces, a.umbilicus, a.scale, a.voxel_size)
    volume, centre, frame = source.volume, source.centre, source.frame
    layers = kit.layers_of(volume, a.z_begin, a.z_end, a.every)
    print(f"{source.surfaces}\n{volume.shape} voxels, {len(layers)} layers",
          flush=True)
    files = kit.surveyed(volume, centre, layers, a.out / "layers",
                         grid=a.grid, planes=a.planes, seed=a.seed)
    rays, outline, chords = [], [], []
    for layer, file in zip(layers, files):
        one, radii, strands = kit.kept(file)
        rays.append(one)
        outline.append(radii)
        chords.append(strands.chords(kit.middle_of(volume, layer)))

    # Only layers that hold a scroll: its outline goes round the umbilicus.
    whole = [k for k, radii in enumerate(outline) if np.isfinite(radii).all()]
    seen, sense, extra = None, None, []
    if len(whole) < 3:
        print("too few whole layers for a shell")
    else:
        value, rows = kit.turn(volume, centre, [layers[k] for k in whole],
                               folder=a.out / "layers")
        if frame.mirrors:
            value, rows = -value, [(layer, -v, c) for layer, v, c in rows]
        seen = kit.sense_of(rows)
        print(f"turn: {value:+.2f} sheets a turn, {seen or 'undecided'}")
        listed, facts = oriented(source, seen)
        # On the way round at one radius a scroll that turns outward has one
        # winding less behind it after a turn.
        sense = {"CW": -1, "ACW": 1, None: 0}[facts["spiral_outward_sense"]]
        sense = -sense if frame.mirrors else sense
        heights = [kit.middle_of(volume, layers[k]) for k in whole]
        outline = shell.smoothed(np.array([outline[k] for k in whole]))
        windings = winding_map(
            Rays.concatenate([rays[k] for k in whole]),
            [chords[k] for k in whole], heights, centre, sense,
            ROOM * np.percentile(outline, 99))
    if sense:
        depth = volume.chunks[0]
        reach = outline * BEYOND

        def strands_of(n):
            return kit.kept(files[whole[n]])[2].inside(centre, reach[n])

        begin = [layers[k] * depth for k in whole]
        numbered = numbering.number_strands(
            [files[k] for k in whole], reach, begin, depth, centre, sense,
            windings, source.predicted_on and Scan(*source.predicted_on))
        np.savez(a.out / "layers" / "numbers.npz", first=numbered.first,
                 number=numbered.number,
                 names=[files[k].name for k in whole], reach=reach,
                 begin=begin, depth=depth,
                 sense=sense, umbilicus=centre.line)
        windings = windings.through(numbered.middle, numbered.number)
        print("{:.1%} of the links along sheets, {:.1%} of the counted ones "
              "and {:.1%} of those between neighbours agree with the numbers"
              .format(*numbered.held), flush=True)
        renumbered = spiral.Renumbered(frame, centre, sense)
        lines = []
        for n, k in enumerate(whole):
            layer = numbering.Layer(strands_of(n), centre)
            rays[k] = numbering.levelled(rays[k], numbered.piece[n],
                                         numbered.turn[n], numbered.number,
                                         sense)
            extra.append(numbering.long_rays(layer, numbered.of(n), centre,
                                             sense, shift=n))
            lines.append(numbering.lines(layer, numbered.of(n), frame,
                                         renumbered))
        numbering.save(a.out / "strands.npz", lines)
    counted = Rays.concatenate(rays)
    every = Rays.concatenate([counted, *extra])
    manifest = store.write(a.out / "winding_inference", frame.rays(every),
                           source={
        "tool": f"sheetrays {__version__}", "surfaces": source.surfaces,
        "umbilicus": source.umbilicus, "fitted_volume": source.fitted,
        "surfaces_to_fit_zyx": frame.matrix.tolist(),
        "z_layers": layers, "planes_per_layer": a.planes, "grid": a.grid,
        "half_length": HALF, "bundle": [WIDTH, HEIGHT], "spacing": SPACING,
        "believed_share": SHARE, "seed": a.seed,
        "levels": "numbered strands" if sense else "counted",
        "long_rays": len(every) - len(counted)})
    print(f"winding_inference: {manifest['num_rays']} rays, "
          f"{manifest['num_crossings']} crossings", flush=True)
    if len(whole) < 3:
        return

    windings.save(a.out / "winding_map.npz", frame, outline=outline)
    last, radii, met = shell.last_winding(
        windings, outline, spiral.Renumbered(frame, centre, sense))
    half = volume.chunks[0] // 2
    grid = shell.surface(heights, shell.smoothed(radii), centre,
                         heights[0] - half, heights[-1] + half)
    grid = frame.points(grid)
    shell.write_tifxyz(
        a.out / "outer_shell", grid, shell.ROWS * frame.size,
        shell.identity_of("outer_shell", grid), name="outer_shell",
        tags=["spiral-outer-shell"], coordinates={
            "volume_uuid": source.scan.get("scan", a.out.name),
            "scale_factor": 1})
    met = np.percentile(met, (5, 25, 50, 75, 95)).round(1).tolist()
    print(f"outer_shell: winding {last}, median radius "
          f"{np.nanmedian(radii):.0f} voxels; the outline of the scroll runs "
          f"on winding {met[0]:.0f} to {met[-1]:.0f}")

    line = [{"x": float(x), "y": float(y), "z": float(z)}
            for z, y, x in frame.points(centre.line)]
    save(a.out / "umbilicus.json", {"control_points": line})
    save(a.out / "facts.json", {
        "scroll": a.scroll, "surfaces": source.surfaces,
        "fitted_volume": source.fitted, "base_shape_zyx": source.shape,
        "surfaces_to_fit_zyx": frame.matrix.tolist(),
        "spiral_outward_sense": seen,
        "sheets_per_turn": None if np.isnan(value) else round(value, 3),
        "turn_layers": [{"surface_layer": layer,
                         "sheets_per_turn": round(v, 3) if v == v else None,
                         "conductance": round(c, 3)} for layer, v, c in rows],
        "num_windings": last,
        "windings_on_the_outline_5_25_50_75_95_percent": met,
        "numbered_pieces": numbered.number.size if sense else 0,
        "share_of_links_that_hold": dict(zip(
            ("along_sheets", "counted", "between_neighbours"),
            numbered.held))
            if sense else None,
        "catalogue": {"z_direction_is_top_to_bottom": listed[0],
                      "left_handed_coordinates": listed[1]}})
    save(a.out / "spiral-inputs.json", inputs(a.out, source, {
        **facts, "base_shape_zyx": source.shape, "num_windings": last}))
    if facts["spiral_outward_sense"] is None:
        print("look the sense of the spiral up and add spiral_outward_sense "
              "to spiral-inputs.json")


def oriented(source, seen):
    """Set the sense seen in the surfaces beside what the catalogue says of
    the volume: (its two flags there, facts for a fit)."""
    listed = source.orientation()
    sense, downward, left_handed, agree = kit.settled(seen, *listed)
    if not agree:
        print(f"the catalogue says {sense}, the surfaces say {seen}: look at "
              "the scan. The catalogue is followed")
    elif None not in listed:
        print(f"the catalogue says {sense} too" if seen
              else f"the catalogue says {sense}")
    elif downward is not None and left_handed is not None:
        print("so z runs from the", "top to the bottom" if downward
              else "bottom to the top", "of the scroll, which the catalogue "
              "leaves open")
    return listed, {"spiral_outward_sense": sense,
                    "z_direction_is_top_to_bottom": downward,
                    "left_handed_coordinates": left_handed}


def save(file, document):
    file.write_text(json.dumps(document, indent=1) + "\n")


def inputs(folder, source, facts):
    """The input manifest that villa's fit_spiral.py reads (--inputs)."""
    scroll = {"name": source.scroll or folder.name,
              "voxel_size_um": source.voxel_size, **facts}
    out = {"schema_version": 1,
           "volume_uuid": source.scan.get("scan", folder.name),
           "scroll": {k: v for k, v in scroll.items() if v is not None},
           "umbilicus": {"path": "umbilicus.json"},
           "winding_inference": "winding_inference"}
    normals = source.scan.get("normals")
    if normals:
        # Only the description: the arrays beside it are large, and are left
        # to the reader to fetch.
        name = normals.rsplit("/", 1)[1]
        (folder / "lasagna").mkdir(exist_ok=True)
        (folder / "lasagna" / name).write_bytes(load(normals))
        out["lasagna"] = {"manifest": f"lasagna/{name}",
                          "original_url": normals}
    return out


def turn(a):
    source = Source(a.scroll, a.surfaces, a.umbilicus)
    layers = kit.layers_of(source.volume, a.z_begin, a.z_end)
    value, rows = kit.turn(source.volume, source.centre, layers,
                           enough=a.enough)
    if source.frame.mirrors:
        value, rows = -value, [(layer, -v, c) for layer, v, c in rows]
    for layer, one, conducts in rows:
        print(f"layer {layer}: {one:+.2f}, conductance {conducts:.2f}")
    seen = kit.sense_of(rows)
    print(f"{value:+.2f} sheets a turn: {seen or 'undecided'}")
    oriented(source, seen)


def middle(a):
    if a.surfaces and a.volume:
        found = centre.find(Volume(a.surfaces), Volume(a.volume), a.sections)
        document = found.document(Frame.scaled(a.scale))
    elif a.scroll:
        try:
            found, document = centre.of(a.scroll, a.sections, scan=a.scan)
        except LookupError as error:
            raise SystemExit(str(error))
    else:
        raise SystemExit("name a scroll, or give --surfaces and --volume")
    write_centre(found, document, a.out)


def write_centre(found, document, file):
    points = document["control_points"]
    for point, section in zip(points, found.sections):
        print("z {z}: y {y}, x {x}, {score} of 100 sheets face away from it, "
              .format(**point) + f"{section.windings():.0f} windings")
    if np.mean([point["score"] for point in points]) < TRUSTED:
        print("at many places it is not seen well which way the sheets face, "
              "so look at the picture before you trust this line")
    if np.median([section.sides(place) for section, place
                  in zip(found.sections, found.line[:, 1:])]) < 0.7:
        print("the sheets do not go round it: this may be a piece of a scroll "
              "without its centre")
    save(file, document)
    seen = file.with_suffix(".png")
    seen.write_bytes(centre.png(centre.picture(found.sections, found.line)))
    print(f"wrote {file}, and {seen} to look at: the colours should go round "
          "the centre", flush=True)


def centre_for(scroll, folder):
    """The file of a centre line that is found for a scroll, if none is
    published."""
    if bucket.umbilici_of(scroll) or not bucket.surfaces_of(scroll):
        return None
    file = folder / "centre.json"
    if not file.is_file():
        print(f"no centre line of {scroll} is published, so one is looked for",
              flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        write_centre(*centre.of(scroll), file)
    return str(file)


def track(a):
    facts = json.loads((a.kit / "facts.json").read_text())
    frame = Frame(facts["surfaces_to_fit_zyx"])
    volume = Volume(facts["surfaces"])
    height, width = facts["base_shape_zyx"][1:]
    z = frame.inverse().points([(z, y, x) for z in a.z for y in (0, height)
                                for x in (0, width)])[:, 0]
    begin = max(int(np.floor(z.min())), 0)
    end = min(int(np.ceil(z.max())), volume.shape[0])
    count, points = tracks.write(a.out, volume, frame, begin, end, a.workers)
    print(f"{a.out}: {count} tracks, {points} points")


def opened(a):
    """What it takes to lay windings of a kit flat between two heights."""
    windings = WindingMap.load(a.kit / "winding_map.npz")
    frame, windings.frame = windings.frame, None
    renumbered = spiral.Renumbered(frame, windings.centre, windings.sense)
    lines = numbering.Lines(a.kit / "strands.npz", frame, renumbered)
    begin, end = lines.begin, lines.end
    if a.z:
        line = np.c_[a.z, frame.points(windings.centre.line)[:, 1:].mean(0)
                     * np.ones((2, 2))]
        low, high = sorted(frame.inverse().points(line)[:, 0])
        begin, end = max(begin, int(low)), min(end, int(np.ceil(high)))
    return lines, windings, frame, renumbered, begin, end


def unroll(a):
    lines, windings, frame, renumbered, begin, end = opened(a)
    first, last = a.windings[0], a.windings[-1]
    strip = Unrolled(lines, windings, first, last, begin, end, renumbered)
    places, on = evened(strip.points(), STEP, strip.once), strip.shown()
    if not a.rough:
        surfaces = json.loads((a.kit / "facts.json").read_text())["surfaces"]
        places, on, _ = settled(Volume(surfaces), places)
        on = on[np.isfinite(places[..., 0])]
    grid = frame.points(places)
    # As it was read: from the outside in, and with the top on top.
    if windings.sense < 0:
        grid = grid[:, ::-1]
    down = json.loads((a.kit / "spiral-inputs.json").read_text())["scroll"]
    down = down.get("z_direction_is_top_to_bottom")
    half = len(grid) // 2
    rises = np.nanmean(grid[half:, :, 0]) > np.nanmean(grid[:half, :, 0])
    if down is not None and rises != down:
        grid = grid[::-1]
    shell.write_tifxyz(a.out, grid, STEP * frame.size,
                       f"windings_{first}_{last}")
    print(f"{a.out}: windings {first} to {last}, {grid.shape[0]} rows and "
          f"{grid.shape[1]} columns {STEP * frame.size:.0f} voxels apart, "
          f"{on.mean():.0%} of it " + ("next to strands" if a.rough
                                       else "on a sheet"))


def settle(a):
    frame = WindingMap.load(a.kit / "winding_map.npz").frame
    surfaces = json.loads((a.kit / "facts.json").read_text())["surfaces"]

    def read(surface):
        return frame.inverse().points(evenly(
            shell.read_tifxyz(surface), STEP * frame.size))

    before, this = [], [read(a.surfaces[0])]
    for name, following in zip_longest(a.surfaces, a.surfaces[1:]):
        after = [read(following)] if following else []
        grid, = this
        moved, on, was_on = settled(Volume(surfaces), grid, before + after)
        out = a.out / name.name if len(a.surfaces) > 1 else a.out
        shell.write_tifxyz(out, frame.points(moved), STEP * frame.size,
                           out.name)
        here = np.isfinite(moved[..., 0])
        print(f"{out}: {on[here].mean():.0%} of it on a sheet, "
              f"{was_on[here].mean():.0%} before", flush=True)
        before, this = this, after


def patch(a):
    lines, windings, frame, renumbered, begin, end = opened(a)
    inputs = json.loads((a.kit / "spiral-inputs.json").read_text())
    last = a.last or inputs["scroll"]["num_windings"]
    strips = (Unrolled(lines, windings, a.first, last, z, min(z + SLAB, end),
                       renumbered)
              for z in range(begin, end, SLAB))
    count = spiral.write(a.out, strips, frame, renumbered, STEP, coordinates={
        "volume_uuid": inputs["volume_uuid"], "scale_factor": 1})
    print(f"{a.out}: {count} patches of windings {a.first} to {last}, and "
          "their marks in abs_winding.json")


def surface(a):
    """A tifxyz surface in voxels of a volume, and how many of them its nodes
    are apart."""
    grid = shell.read_tifxyz(a.surface) / a.scale
    return grid, float(np.nanmedian(
        np.linalg.norm(np.diff(grid, axis=0), axis=-1)))


def layered(a):
    grid, across = surface(a)
    size = cut_layers(Volume(a.volume, threads=16), grid, a.out,
                      across=across, depth=a.depth)
    print(f"{a.out}: {size[0]} layers of {size[1]} x {size[2]} pixels")


def painted(a):
    grid, across = surface(a)
    picture = paint(Volume(a.volume, threads=16), grid, pixel=a.pixel,
                    across=across, depth=a.depth, mean=a.mean)
    tifffile.imwrite(a.out, picture, compression="zlib")
    print(f"{a.out}: {picture.shape[0]} x {picture.shape[1]} pixels")


def winding(a):
    place = np.array(a.place)
    points, offset, number = numbering.load(a.kit / "strands.npz")
    away = np.linalg.norm(points - place, axis=1)
    k = away.argmin()
    if away[k] < NEAR:
        line = np.searchsorted(offset, k, "right") - 1
        print(f"winding {number[line]}, whose sheet passes {away[k]:.0f} "
              "voxels from there")
    else:
        windings = WindingMap.load(a.kit / "winding_map.npz")
        found = windings([place])[0] + spiral.Renumbered(
            windings.frame, windings.centre, windings.sense)(
                windings.frame.inverse().points([place]))[0]
        print(f"no sheet is seen there; it is about winding {found:.0f}")


def describe(a):
    rays, manifest = store.read(a.store)
    number = np.diff(rays.offset)
    inner = np.ones(len(rays.crossing), bool)
    inner[rays.offset[1:] - 1] = False
    gap = np.diff(rays.crossing, append=0)[inner]
    z = rays.origin[:, 0]
    print(json.dumps({
        "rays": len(rays), "crossings": len(rays.crossing),
        "pairs of neighbours": int(inner.sum()),
        "rays long enough for pairs 3 or more apart":
            int((number >= 4).sum()),
        "crossings per ray, 10/50/90 %":
            np.percentile(number, (10, 50, 90)).tolist(),
        "distance of neighbours in voxels, 10/50/90 %":
            np.percentile(gap, (10, 50, 90)).round(1).tolist(),
        "z of the rays": [round(float(z.min())), round(float(z.max()))],
        "fingerprint": manifest["fingerprint"]}, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sheetrays", description=__doc__)
    commands = parser.add_subparsers(required=True)

    source = argparse.ArgumentParser(add_help=False)
    source.add_argument("scroll", nargs="?", help="scroll in the open-data "
                        "bucket, such as PHerc0332")
    source.add_argument("--surfaces", help="surface volume (zarr v2), instead "
                        "of the published one")
    source.add_argument("--umbilicus", help="centre line in villa's JSON "
                        "format, instead of the published one; build finds "
                        "one by itself if there is none")
    source.add_argument("--z-begin", type=int, default=0)
    source.add_argument("--z-end", type=int)

    b = commands.add_parser("build", parents=[source], help="number the "
                            "sheets of a scroll, and write its kit: lines, "
                            "map, and the inputs of the spiral fitter")
    b.add_argument("--out", type=Path, required=True, help="output folder")
    b.add_argument("--scale", type=float, default=1.0, help="size of a "
                   "surface voxel in voxels of the volume you fit in")
    b.add_argument("--voxel-size", type=float, help="voxel size of the "
                   "volume you fit in, micrometres, if not a published one")
    b.add_argument("--every", type=int, default=1,
                   help="use every n-th layer of chunks")
    b.add_argument("--planes", type=int, default=2,
                   help="planes of rays per layer of chunks")
    b.add_argument("--grid", type=float, default=96.0,
                   help="distance between rays in a plane, voxels")
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(run=build)

    t = commands.add_parser("turn", parents=[source], help="tell only which "
                            "way the scroll turns")
    t.add_argument("--enough", type=float, default=kit.ENOUGH, help="stop "
                   "once the ways round conduct this well together")
    t.set_defaults(run=turn)

    m = commands.add_parser("centre", help="find the centre line of a scroll "
                            "that has none published, from its surfaces and "
                            "the scan")
    m.add_argument("scroll", nargs="?", help="scroll in the open-data bucket, "
                   "such as PHerc1447")
    m.add_argument("--scan", help="its number, such as 20250820131727, if "
                   "surfaces were predicted on several scans of the scroll; "
                   "otherwise the newest is taken")
    m.add_argument("--surfaces", help="surface volume (zarr v2) with voxels "
                   f"about {PIXEL:.0f} micrometres wide, instead of the "
                   "published one")
    m.add_argument("--volume", help="scan with the same voxels, 0 outside of "
                   "the scroll")
    m.add_argument("--scale", type=float, default=1.0, help="size of these "
                   "voxels in those that the line is wanted in")
    m.add_argument("--sections", type=int, default=centre.SECTIONS,
                   help="heights at which to look")
    m.add_argument("--out", type=Path, required=True, help="JSON file to "
                   "write, in the format of the published ones; a picture to "
                   "check it goes beside it")
    m.set_defaults(run=middle)

    s = commands.add_parser("tracks", help="write surface tracks for a part "
                            "of a scroll that has a kit")
    s.add_argument("kit", type=Path)
    s.add_argument("--z", type=int, nargs=2, required=True,
                   metavar=("BEGIN", "END"), help="heights in the fit volume")
    s.add_argument("--out", type=Path, required=True, help="file to write, "
                   "or to go on with")
    s.add_argument("--workers", type=int, default=os.cpu_count())
    s.set_defaults(run=track)

    u = commands.add_parser("unroll", help="lay windings of a scroll that has "
                            "a kit flat, as a tifxyz surface with the outer "
                            "end on the left")
    u.add_argument("kit", type=Path)
    u.add_argument("windings", type=int, nargs="+", help="a winding, or the "
                   "first and the last of a strip")
    u.add_argument("--z", type=int, nargs=2, metavar=("BEGIN", "END"),
                   help="heights in the fit volume; all, if left out")
    u.add_argument("--rough", action="store_true", help="faster: do not read "
                   "the surfaces to settle on the sheets between the strands")
    u.add_argument("--out", type=Path, required=True, help="folder to write")
    u.set_defaults(run=unroll)

    s = commands.add_parser("settle", help="move a surface, such as a piece "
                            "of a fit, across itself onto the sheets that are "
                            "seen next to it")
    s.add_argument("kit", type=Path)
    s.add_argument("surfaces", type=Path, nargs="+", metavar="surface",
                   help="tifxyz surface; windings of one fit are best given "
                   "together and in their order, as then no two of them end "
                   "on the same sheet")
    s.add_argument("--out", type=Path, required=True, help="folder to write, "
                   "with several surfaces one in it for each")
    s.set_defaults(run=settle)

    c = commands.add_parser("patches", help="cut the windings of a part of a "
                            "scroll that has a kit into patches, each marked "
                            "with its winding, for a fit to follow")
    c.add_argument("kit", type=Path)
    c.add_argument("--z", type=int, nargs=2, metavar=("BEGIN", "END"),
                   help="heights in the fit volume; all, if left out")
    c.add_argument("--first", type=int, default=1, help="innermost winding")
    c.add_argument("--last", type=int, help="outermost winding, if not the "
                   "last one of the scroll")
    c.add_argument("--out", type=Path, required=True, help="folder to write")
    c.set_defaults(run=patch)

    p = commands.add_parser("paint", help="paint an unrolled winding with a "
                            "volume, such as the scan or predicted ink")
    p.add_argument("surface", type=Path, help="tifxyz surface")
    p.add_argument("volume", help="zarr v2 volume")
    p.add_argument("--scale", type=float, default=1.0, help="size of a voxel "
                   "of the volume in voxels of the surface")
    p.add_argument("--pixel", type=float, default=2.0, help="side of a pixel, "
                   "in voxels of the volume")
    p.add_argument("--depth", type=int, default=6, help="look this many "
                   "voxels to both sides of the surface")
    p.add_argument("--mean", action="store_true", help="take the mean of what "
                   "is seen there, as is best for the scan, and not the most, "
                   "as is best for ink")
    p.add_argument("--out", type=Path, required=True, help="tif file to write")
    p.set_defaults(run=painted)

    p = commands.add_parser("layers", help="cut the layers of the scan about "
                            "an unrolled winding, as a zarr v2 array for ink "
                            "detection")
    p.add_argument("surface", type=Path, help="tifxyz surface")
    p.add_argument("volume", help="zarr v2 volume")
    p.add_argument("--scale", type=float, default=1.0, help="size of a voxel "
                   "of the volume in voxels of the surface")
    p.add_argument("--depth", type=int, default=10, help="layers to each "
                   "side of the surface, one voxel apart; they run inward, "
                   "as in the published ones")
    p.add_argument("--out", type=Path, required=True, help="folder to write")
    p.set_defaults(run=layered)

    w = commands.add_parser("winding", help="tell which winding of a scroll "
                            "that has a kit a place is on")
    w.add_argument("kit", type=Path)
    w.add_argument("place", type=float, nargs=3, metavar=("Z", "Y", "X"),
                   help="in voxels of the fit volume")
    w.set_defaults(run=winding)

    d = commands.add_parser("describe", help="summarise a store of rays")
    d.add_argument("store", type=Path)
    d.set_defaults(run=describe)

    arguments = parser.parse_args(argv)
    arguments.run(arguments)


if __name__ == "__main__":
    main()
