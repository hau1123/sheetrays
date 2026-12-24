"""Write and read ray stores in the spiral fitter's own format.

The format is ``winding_inference_crossings`` version 1, which
``villa/spiral-fitting/winding_supervision.py`` reads when
``dense_spacing_mode`` is ``winding_model``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .rays import Rays

ARTIFACT_TYPE = "winding_inference_crossings"
FORMAT_VERSION = 1
#: Manifest keys the fitter leaves out of the fingerprint.
VOLATILE = ("fingerprint", "elapsed_seconds", "export_workers",
            "rays_per_task")


def fingerprint(manifest: dict) -> str:
    view = {k: v for k, v in manifest.items() if k not in VOLATILE}
    view["shards"] = [{k: v for k, v in shard.items()
                       if k != "elapsed_seconds"}
                      for shard in manifest.get("shards", [])]
    text = json.dumps(view, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write(folder, rays: Rays, *, source: dict) -> dict:
    """Write ``rays``, in voxels of the volume the spiral is fitted in, as a
    one-shard store and return its manifest, which records ``source``."""
    folder = Path(folder)
    shard = folder / "shard_0"
    shard.mkdir(parents=True, exist_ok=True)
    arrays = {
        "ray_origin_zyx": rays.origin.astype("<f4"),
        "ray_step_zyx": rays.step.astype("<f4"),
        # Levels are relative to each ray's first crossing: no absolute
        # winding is known, and the fitter's losses use differences only.
        "seed_winding": np.zeros(len(rays), "<i2"),
        "crossing_t": rays.crossing.astype("<f4"),
        "crossing_level": rays.level.astype("<i2"),
        "crossing_offsets": rays.offset.astype("<i8"),
    }
    described = {}
    for name, value in arrays.items():
        path = shard / f"{name}.npy"
        np.save(path, value)
        described[name] = {
            "file": path.name, "shape": list(value.shape),
            "dtype": value.dtype.str,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = {
        "artifact_type": ARTIFACT_TYPE,
        "format_version": FORMAT_VERSION,
        "coordinate_order": "zyx",
        "coordinate_space": "reference zarr scale-0 voxels",
        "num_rays": len(rays),
        "num_crossings": len(rays.crossing),
        "source": source,
        "shards": [{"name": shard.name, "arrays": described}],
    }
    manifest["fingerprint"] = fingerprint(manifest)
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n")
    np.save(folder / "support.npy", rays.support)
    return manifest


def read(folder) -> tuple[Rays, dict]:
    """Rays and manifest of a store."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("artifact_type") != ARTIFACT_TYPE:
        raise ValueError(f"not a ray store: {folder}")
    if manifest["fingerprint"] != fingerprint(manifest):
        raise ValueError(f"manifest fingerprint does not match: {folder}")
    parts = []
    for shard in manifest["shards"]:
        value = {name: np.load(folder / shard["name"] / a["file"])
                 for name, a in shard["arrays"].items()}
        parts.append(Rays(value["ray_origin_zyx"], value["ray_step_zyx"],
                          value["crossing_offsets"], value["crossing_t"],
                          value["crossing_level"].astype(np.int32),
                          np.zeros(len(value["crossing_t"]), np.float32)))
    rays = Rays.concatenate(parts)
    support = folder / "support.npy"
    if support.is_file():
        rays.support = np.load(support)
    return rays, manifest
