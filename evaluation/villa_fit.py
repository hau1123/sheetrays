"""Run villa's spiral fitter on a kit, and see what it made of it.

    python villa_fit.py inputs KIT WINDOW --z 8750 8950 --radius 3400 \\
        [--patches FOLDER] [--rays model=STORE] [--fibres fibers.afv]
    (cd $VILLA/spiral-fitting && FIT_SPIRAL_OUT_DIR=WINDOW/sheetrays \\
        FIT_SPIRAL_CONFIG_OVERRIDES="$(cat WINDOW/config-sheetrays.json)" \\
        python fit_spiral.py --inputs WINDOW/inputs-sheetrays.json \\
        --object-store WINDOW/scroll.vcobj --object-store-author me \\
        --cache WINDOW/cache)
    python villa_fit.py sheets KIT WINDOW/sheetrays ... --at 8850
    python villa_fit.py picture KIT WINDOW/sheetrays --at 8850 --out fit.jpg \\
        --crop Y X HEIGHT WIDTH ZOOM

Needs an environment in which villa's fit_spiral.py runs, and VILLA set to a
checkout of https://github.com/ScrollPrize/villa. ``FIT_SPIRAL_DEVICE=cpu``
runs the fitter without a GPU. inputs-none.json leaves out the rays. The
configs switch on whatever is in the window.

To compare with, ``--rays`` and ``--fibres`` take what the team publishes for
PHerc. Paris 4: the rays of its winding model and its fibre traces.
paris4_data.py fetches its patches and marks for ``--patches``, and its outer
shell for ``--shell``, to which ``--windings 130`` belongs.
"""

from __future__ import annotations

import argparse
import colorsys
import json
import os
import sqlite3
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from sheetrays import turns
from sheetrays.frame import Frame, Umbilicus
from sheetrays.volume import Volume
from sheetrays.web import fetch, load

FITTER = Path(os.environ.get("VILLA", "villa")) / "spiral-fitting"
#: What the fitter follows without patches: the rays, the outer shell and the
#: published normals. No tracks, fibres or marks made by hand.
CONFIG = {
    "input_use_tracks": False, "input_use_fibers": False,
    "input_disable_patches": True, "input_use_pcl_absolute": False,
    "input_use_pcl_relative": False, "input_use_pcl_same_winding": False,
    "input_use_pcl_drawn_control_points": False,
    "optimizer_num_training_steps": 1201, "optimizer_learning_rate": 1e-4}
#: And with patches. The fitter scales the counts by the height of the window.
FOLLOW = {
    "input_disable_patches": False, "input_use_pcl_absolute": True,
    "input_use_pcl_relative": True, "input_use_pcl_same_winding": True,
    "sample_count_patches_per_step": 950,
    "sample_count_patches_per_step_for_dt": 1,
    "sample_count_points_per_patch": 100,
    "sample_count_absolute_winding_pcls": 190}
#: And with fibres.
THREAD = {"input_use_fibers": True,
          "sample_count_unattached_pcls_per_step": 1500,
          "sample_count_unattached_pcl_points_per_step": 32}
#: And without rays: how close the sheets are comes with the normals.
BARE = {"dense_spacing_mode": "grad_mag"}
#: Voxels of a fibre file to one of the window, how far beyond the window a
#: fibre is kept, and the shortest piece that is, in voxels of the window.
FINER, MARGIN, SHORTEST = 4, 8, 30


def normals(url, folder, first, last, voxels):
    """Copy the part of the published normals that a window needs."""
    base, name = url.rsplit("/", 1)
    manifest = json.loads(load(url))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(manifest))
    level = round(manifest["base_shape_zyx"][0] / voxels)

    def copy(path):
        if not (folder / path).is_file():
            found = fetch(f"{base}/{path}")
            if found is not None:
                (folder / path).parent.mkdir(parents=True, exist_ok=True)
                (folder / path).write_bytes(found)

    for channel in ("nx", "ny", "grad_mag"):
        group = manifest["groups"][channel]
        array = group["zarr"]
        for file in (f"{array.rsplit('/', 1)[0]}/.zattrs",
                     f"{array.rsplit('/', 1)[0]}/.zgroup", f"{array}/.zarray"):
            copy(file)
        meta = json.loads((folder / array / ".zarray").read_text())
        depth = meta["chunks"][0] * 2 ** group["scaledown"] // level
        count = [-(-n // c) for n, c in zip(meta["shape"], meta["chunks"])]
        sign = meta.get("dimension_separator", ".")
        rows = range(max(0, (first - 160) // depth),
                     min(count[0], (last + 160) // depth + 1))
        with ThreadPoolExecutor(32) as pool:
            list(pool.map(copy, [
                f"{array}/" + sign.join(map(str, (i, j, k))) for i in rows
                for j in range(count[1]) for k in range(count[2])]))


def fibres(file, first, last):
    """The pieces inside a window of the fibres in one of villa's fibre files:
    a name, the family (H or V) and the xyz points, in voxels of the file."""
    low, high = (first - MARGIN) * FINER, (last + MARGIN) * FINER
    db = sqlite3.connect(f"file:{file}?mode=ro", uri=True)
    for number, family in db.execute(
            "SELECT id, family FROM fibers WHERE max_z >= ? AND min_z <= ?",
            (low, high)).fetchall():
        blocks = [np.frombuffer(b, "<f8").reshape(-1, 3) for b, in db.execute(
            "SELECT points FROM blocks WHERE fiber_id = ? "
            "ORDER BY first_segment", (number,))]
        # Each block begins with the last point of the one before.
        points = np.concatenate([blocks[0]] + [b[1:] for b in blocks[1:]])
        inside = (points[:, 2] >= low) & (points[:, 2] <= high)
        ends = np.flatnonzero(np.diff(inside, prepend=False, append=False))
        for a, b in ends.reshape(-1, 2):
            piece = points[a:b]
            if length(piece) >= SHORTEST * FINER:
                yield f"{number}:{a}", family, piece


def length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def add_fibres(db, pieces, volume):
    """Put pieces of fibres into an object store."""
    def array(name, values, kind, *shape):
        return {"name": name, "dtype": kind, "shape": shape,
                "data": np.asarray(values, kind).tobytes()}

    count = 0
    while batch := list(islice(pieces, 500)):
        names = [str(uuid.uuid5(uuid.NAMESPACE_URL, name))
                 for name, _, _ in batch]
        with db.write(expected_versions=dict.fromkeys(names)) as change:
            for name, (title, family, points) in zip(names, batch):
                change.upsert_object({
                    "uuid": name, "kind": "fiber", "name": title,
                    "format_version": 4, "fiber": {
                        "family": family, "control_point_count": 0,
                        "line_point_count": len(points),
                        "length": length(points), "bbox": [
                            *points.min(0).tolist(), *points.max(0).tolist()]},
                    "meta": {"coordinates": {
                        "volume_uuid": volume, "scale_factor": FINER}}})
                change.put_geometry(name, {"kind": "fiber", "arrays": [
                    array("control_points", [], "<f8", 0, 3),
                    array("control_point_ids", [], "<i8", 0),
                    array("line_points", points, "<f8", len(points), 3)]})
        count += len(batch)
    return count


def object_store(path, volume, shell, patches=None):
    """An object store that holds the outer shell, and patches with their
    marks, if there are any."""
    from vc_object_store import ObjectStore

    path.unlink(missing_ok=True)
    sources = [("surface", shell)]
    if patches:
        sources += [("surface", patches)] + [
            ("point_collection", marks) for marks in patches.glob("*.json")]
    with ObjectStore.create(str(path), author="me", hostname="host") as db:
        for kind, source in sources:
            report = db.ingest_geometry_source(
                kind, str(source),
                coordinate_context={"volume_uuid": volume, "scale_factor": 1},
                uuid_namespace=str(uuid.NAMESPACE_URL),
                renumber_point_ids=kind != "surface")
            wrong = report["problems"] or report["fatal_error"]
            if wrong:
                sys.exit(f"{source}: {wrong}")
            print(f"{source}: {report['ingested']} objects")


def inputs(a):
    kit, out = a.kit.resolve(), a.window.resolve()
    manifest = json.loads((kit / "spiral-inputs.json").read_text())
    url = manifest["lasagna"]["original_url"]
    normals(url, out / "lasagna", *a.z,
            manifest["scroll"]["base_shape_zyx"][0])
    object_store(out / "scroll.vcobj", manifest["volume_uuid"],
                 a.shell or kit / "outer_shell", a.patches)
    if a.fibres:
        from vc_object_store import ObjectStore

        with ObjectStore.open(str(out / "scroll.vcobj"), author="me") as db:
            count = add_fibres(db, fibres(a.fibres, *a.z),
                               manifest["volume_uuid"])
        print(f"{a.fibres}: {count} pieces of fibres")
    manifest["umbilicus"]["path"] = str(kit / "umbilicus.json")
    if a.windings:
        manifest["scroll"]["num_windings"] = a.windings
    manifest["lasagna"]["manifest"] = "lasagna/" + url.rsplit("/", 1)[1]
    stores = {"sheetrays": kit / "winding_inference", "none": None}
    stores |= {name: Path(path).resolve() for name, path
               in (item.split("=", 1) for item in a.rays)}
    for name, store in stores.items():
        manifest.pop("winding_inference", None)
        if store:
            manifest["winding_inference"] = str(store)
        (out / f"inputs-{name}.json").write_text(
            json.dumps(manifest, indent=1))
        (out / f"config-{name}.json").write_text(json.dumps(
            CONFIG | (FOLLOW if a.patches else {})
            | (THREAD if a.fibres else {}) | ({} if store else BARE)
            | {"z_begin": a.z[0], "z_end": a.z[1],
               "model_flow_bounds_radius": a.radius}, indent=1))


class Fit:
    """A finished fit of villa's fitter."""

    def __init__(self, run, kit):
        import torch
        sys.path.insert(0, str(FITTER))
        import fit_spiral
        from sample_spiral import get_theta_and_radii

        self.torch, self.radii = torch, get_theta_and_radii
        file = sorted(Path(run).glob("*/checkpoint_fitted.ckpt"))[-1]
        saved = torch.load(file, map_location="cpu", weights_only=False)
        config = fit_spiral.Config().as_dict()
        config.update({k: v for k, v in saved["cfg"].items() if k in config})
        self.z = int(saved["z_begin"]), int(saved["z_end"])
        self.sense = saved["spiral_outward_sense"]
        z = np.arange(*self.z)
        reach = config["model_flow_bounds_radius"]
        margin = config["model_flow_bounds_z_margin"]
        model = fit_spiral.SpiralAndTransform(
            flow_integration_steps=config["model_num_flow_integration_steps"],
            flow_integration_solver=config["model_flow_integration_solver"],
            umbilicus_zyx=torch.from_numpy(np.concatenate(
                [z[:, None], Umbilicus(Path(kit) / "umbilicus.json")(z)],
                -1).astype(np.float32)),
            flow_min_corner_zyx=torch.tensor(
                [self.z[0] - margin, -reach, -reach]),
            flow_max_corner_zyx=torch.tensor(
                [self.z[1] + margin, reach, reach]),
            config=config, spiral_outward_sense=self.sense)
        model.load_state_dict(saved["spiral_and_transform"])
        with torch.no_grad():
            self.transform = model.eval().get_slice_to_spiral_transform()
            self.pitch = model.get_dr_per_winding()

    def __call__(self, zyx):
        """(winding, angle) of points; the winding jumps by one where the
        angle passes 0."""
        out = []
        with self.torch.no_grad():
            for part in np.array_split(np.asarray(zyx, np.float32),
                                       len(zyx) // 200000 + 1):
                there = self.transform(self.torch.from_numpy(part))
                angle, _, radius = self.radii(there[..., 1:], self.pitch)
                out.append(np.stack([radius / self.pitch, angle]))
        return np.concatenate(out, 1)

    def between(self, one, two):
        """Windings from places out to others, the short way round."""
        winding, angle = self(np.concatenate([one, two])).reshape(2, 2, -1)
        return winding[1] - winding[0] + jumps(angle, 0)[0]


def frame_of(kit):
    """From voxels of the surfaces to those of the fitted volume."""
    facts = json.loads((kit / "facts.json").read_text())
    return Frame(facts["surfaces_to_fit_zyx"])


def jumps(angle, axis=-1):
    """What to add to the winding for every step of the angle past 0."""
    step = np.diff(angle, axis=axis)
    return (step > np.pi).astype(int) - (step < -np.pi)


def sheets(a):
    """Whether the sheets keep their winding on the way round, and whether
    the spiral runs on them: all sheets are one, so the fraction of a winding
    should be the same on all of them."""
    facts = json.loads((a.kit / "facts.json").read_text())
    volume, frame = Volume(facts["surfaces"]), frame_of(a.kit)
    middle = np.r_[a.at, Umbilicus(a.kit / "umbilicus.json")(a.at)]
    z = int(round(frame.inverse().points(middle)[0]))
    plane = volume.read((z, 0, 0), (z + 1, *volume.shape[1:]))[0] > 127
    strands = [frame.points(np.c_[np.full(len(p[::10]), z), p[::10]])
               for p in turns.strands_of(plane) if len(p) >= 100]
    for run in a.runs:
        fit = Fit(run, a.kit)
        across = around = total = 0
        phase = []
        for p in strands:
            winding, angle = fit(p)
            if winding.min() < 1:
                continue
            winding = winding + np.r_[0, np.cumsum(jumps(angle))]
            turn = np.unwrap(angle) / (2 * np.pi)
            phase.append(np.exp(2j * np.pi * winding))
            total += np.ptp(turn)
            turn -= turn.mean()
            across += turn @ winding
            around += turn @ turn
        phase = np.concatenate(phase)
        phase *= np.conj(phase.mean()) / abs(phase.mean())
        print(f"{Path(run).name}: {fit.sense}, the sheets drift "
              f"{across / around:+.2f} windings a turn (over {total:.0f} "
              f"turns of sheets); {(phase.real > 0).mean():.1%} of their "
              "length within a quarter winding of the spiral, "
              f"{(phase.real > np.cos(0.3 * np.pi)).mean():.1%} within 0.15 "
              "(chance: 50%, 30%)")


def picture(a):
    """The fitted spiral, drawn on the CT."""
    from figures import grey
    from PIL import Image

    facts = json.loads((a.kit / "facts.json").read_text())
    fit = Fit(a.runs[0], a.kit)
    y, x, height, width, zoom = a.crop
    scan = Volume(facts["fitted_volume"])
    image = np.array(grey(scan.read((a.at, y, x), (
        a.at + 1, y + height, x + width))[0], zoom))
    yy, xx = np.meshgrid(
        *(start + (np.arange(size * zoom) + 0.5) / zoom - 0.5
          for start, size in ((y, height), (x, width))), indexing="ij")
    winding, angle = fit(np.stack([np.full(yy.size, a.at), yy.ravel(),
                                   xx.ravel()], -1)).reshape(2, *yy.shape)
    part = winding % 1
    line = np.zeros(yy.shape, bool)
    line[:-1] |= abs(np.diff(part, axis=0)) > 0.5
    line[:, :-1] |= abs(np.diff(part, axis=1)) > 0.5
    line |= np.roll(line, 1, 0) | np.roll(line, 1, 1)
    radius = winding + angle / (2 * np.pi)
    line &= (radius > 1) & (radius < facts["num_windings"] + 0.5)
    wheel = np.array([[255 * v for v in colorsys.hsv_to_rgb(h / 256, 0.95, 1)]
                      for h in range(256)], np.uint8)
    image[line] = wheel[(radius[line] * 256 / 12 % 256).astype(int)]
    Image.fromarray(image).save(a.out, quality=88)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(required=True)
    c = commands.add_parser("inputs")
    c.add_argument("kit", type=Path)
    c.add_argument("window", type=Path)
    c.add_argument("--z", type=int, nargs=2, required=True)
    c.add_argument("--radius", type=int, default=3200, help="how far from "
                   "the umbilicus the scroll reaches there, in voxels")
    c.add_argument("--rays", nargs="*", default=[], help="NAME=STORE")
    c.add_argument("--patches", type=Path, help="folder that sheetrays "
                   "patches or paris4_data.py wrote")
    c.add_argument("--shell", type=Path, help="outer shell, if not the "
                   "one of the kit")
    c.add_argument("--windings", type=int, help="up to the outer shell, if "
                   "not the number that the kit has")
    c.add_argument("--fibres", type=Path, help="fibre file of villa (.afv)")
    c.set_defaults(run=inputs)
    for name, run in (("sheets", sheets), ("picture", picture)):
        c = commands.add_parser(name)
        c.add_argument("kit", type=Path)
        c.add_argument("runs", nargs="+")
        c.add_argument("--at", type=int, help="z of the plane")
        c.add_argument("--out", type=Path)
        c.add_argument("--crop", type=int, nargs=5,
                       help="y x height width zoom")
        c.set_defaults(run=run)
    arguments = parser.parse_args()
    arguments.run(arguments)
