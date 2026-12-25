"""Read a flat winding for ink, without a GPU.

    sheetrays unroll KIT FIRST LAST --out flat
    sheetrays layers flat SCAN.zarr/0 --out layers.zarr
    VILLA=villa python read_ink.py layers.zarr MODEL.pth --out ink.tif

MODEL is a checkpoint of villa's ink detection for scans of about 9 um, such
as Reader V4 (https://huggingface.co/domenicor046/reader-v4) or the team's own
(https://huggingface.co/scrollprize/ink_9um). With a GPU, villa's program
``vesuvius.ink_detection.inference.infer`` does the same faster. This one runs
the same network in half precision, tile by tile, in several processes: about
two seconds of one core for a tile of 384 pixels.

Needs VILLA set to a checkout of https://github.com/ScrollPrize/villa and an
environment in which its models can be loaded (``uv sync --extra models`` in
villa/vesuvius).
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import tifffile

from sheetrays.volume import Volume

PACKAGE = Path(os.environ.get("VILLA", "villa")) / "vesuvius" / "src"
#: Side of a tile, and from one to the next.
TILE, STRIDE = 384, 288
#: Tiles with less papyrus than this are not worth reading.
LEAST = 0.3

_own = {}


def network(checkpoint):
    """villa's network with the weights of a checkpoint, in half precision."""
    import torch
    sys.path.insert(0, str(PACKAGE))
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model

    kept = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = dict(kept["config"])
    # The loss is for training only, and villa does not know every one.
    if "terms" in config.get("loss", {}):
        config["loss"] = {"terms": [
            term for term in config["loss"]["terms"]
            if term["name"] == "LabelSmoothedDCAndBCELoss"]}
    model = make_model(InkConfig.from_mapping(config))
    model.load_state_dict(kept["model"])
    model = model.eval().to(torch.bfloat16)
    for part in model.modules():
        if isinstance(part, (torch.nn.InstanceNorm2d,
                             torch.nn.InstanceNorm3d)):
            part.float()
    model.network.to(memory_format=torch.channels_last)
    return model


def evened(tile):
    """The values of a tile less their median, by their spread: villa's
    "robust" normalisation."""
    low, high = np.percentile(tile, (1, 99))
    value = np.clip(tile.astype(np.float32), low, high)
    value -= np.median(value)
    spread = 1.4826 * np.median(abs(value))
    return value / (spread if spread > 1e-6 else max(float(tile.std()), 1e-6))


def ready(layers, checkpoint):
    import torch
    torch.set_num_threads(1)
    _own.update(layers=Volume(layers, threads=4), model=network(checkpoint))


def read(corner, deep):
    """How likely there is ink in the pixels of a tile, or None."""
    import torch
    layers, model = _own["layers"], _own["model"]
    first = (layers.shape[0] - deep) // 2
    tile = layers.read((first, *corner),
                       (first + deep, corner[0] + TILE, corner[1] + TILE))
    seen = tile[deep // 2] > 0
    if seen.mean() < LEAST:
        return None
    block = torch.from_numpy(evened(tile))[None, None].to(torch.bfloat16)
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        out = model.network(model.depth_fusion(block).to(
            memory_format=torch.channels_last))
        out = out["ink"] if isinstance(out, dict) else out
    return torch.sigmoid(out.float())[0, 0].numpy(), seen


def places(length):
    """Where tiles begin along a side."""
    last = max(length - TILE, 0)
    return sorted({min(i, last) for i in range(0, last + STRIDE, STRIDE)})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layers", help="what `sheetrays layers` wrote")
    parser.add_argument("model", type=Path)
    parser.add_argument("--deep", type=int, default=17,
                        help="layers that the model looks at")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()

    height, width = Volume(a.layers).shape[1:]
    # Tiles overlap, and count most in their middle.
    weight = np.hanning(TILE + 2)[1:-1].astype(np.float32)
    weight = np.outer(weight, weight)
    picture = np.zeros((height, width), np.uint8)
    size = np.maximum((height, width), TILE)
    ink, share = np.zeros((2, *size), np.float32)
    rows, columns = places(height), places(width)
    corners = [(i, j) for i in rows for j in columns]
    with ProcessPoolExecutor(a.workers, initializer=ready,
                             initargs=(a.layers, a.model)) as pool:
        done = pool.map(partial(read, deep=a.deep), corners)
        for n, ((i, j), found) in enumerate(zip(corners, done), 1):
            if found is not None:
                here = np.s_[i:i + TILE, j:j + TILE]
                ink[here] += found[0] * weight * found[1]
                share[here] += weight * found[1]
            if n % len(columns) == 0:
                print(f"{n} of {len(corners)} tiles", flush=True)
    np.divide(ink, share, out=ink, where=share > 0)
    picture[:] = np.rint(ink[:height, :width] * 255)
    tifffile.imwrite(a.out, picture, compression="zlib")


if __name__ == "__main__":
    main()
