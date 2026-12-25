"""What the open-data bucket of the Vesuvius Challenge holds of a scroll."""

from __future__ import annotations

import gzip
import json
import re
import urllib.parse
from xml.etree import ElementTree

import numpy as np

from .frame import Frame
from .web import fetch, load

OPEN_DATA = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SURFACES = re.compile(r"/(\d+)-surface-(?:\d+-surface-)?m7-L(\d)-th0\.2\.zarr")


def listing(prefix: str, delimiter: str = "/") -> list[str]:
    """Folder and object names directly below a prefix ("" lists all)."""
    names, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix, "delimiter": delimiter}
        if token:
            query["continuation-token"] = token
        tree = ElementTree.fromstring(
            fetch(OPEN_DATA + "?" + urllib.parse.urlencode(query)))
        space = tree.tag.partition("}")[0] + "}"
        names += [e.findtext(space + "Prefix")
                  for e in tree.iter(space + "CommonPrefixes")]
        names += [e.findtext(space + "Key")
                  for e in tree.iter(space + "Contents")]
        token = tree.findtext(space + "NextContinuationToken")
        if not token:
            return names


def scan_of(surfaces: str) -> tuple[str, int] | None:
    """Scan and level that published m7 surfaces were predicted on."""
    found = SURFACES.search(surfaces)
    if not found:
        return None
    return found[1], int(found[2])


def surfaces_of(scroll: str) -> list[str]:
    """A scroll's m7 surface volumes, the newest last."""
    return [f"{OPEN_DATA}{k}0" for k in listing(
        f"{scroll}/representations/predictions/surfaces/") if scan_of(k)]


def umbilici_of(scroll: str) -> list[str]:
    """A scroll's centre lines, the newest last."""
    return [OPEN_DATA + k
            for k in listing(f"{scroll}/representations/umbilicus/")
            if k.endswith(".json")]


def published(scroll: str) -> tuple[str, str]:
    """(surface volume, umbilicus file) of a scroll, from one scan if there is
    such a pair, else the newest of each."""
    surfaces, umbilici = surfaces_of(scroll), umbilici_of(scroll)
    if not surfaces or not umbilici:
        raise LookupError(
            f"{scroll}: {len(surfaces)} volumes of m7 surfaces and "
            f"{len(umbilici)} umbilici are published; pass --surfaces and "
            "--umbilicus, which sheetrays centre can find")
    for umbilicus in reversed(umbilici):
        for surface in reversed(surfaces):
            if scan_of(surface)[0] == number(umbilicus):
                return surface, umbilicus
    return surfaces[-1], umbilici[-1]


def surfaces_in(scroll: str, scan: str | None) -> str:
    """The m7 surfaces that were predicted on a scan, or the newest."""
    found = [s for s in surfaces_of(scroll) if scan in (None, scan_of(s)[0])]
    if not found:
        raise LookupError(f"{scroll} has no m7 surfaces"
                          + f" of scan {scan}" * bool(scan))
    return found[-1]


def drawn_in(umbilicus: str) -> str | None:
    """The scan that a centre line says it belongs to."""
    about = json.loads(load(umbilicus)).get("metadata", {})
    volume = about.get("volume") or about.get("source_volume")
    return volume and number(volume)


def coarse(scroll: str, pixel: float, scan: str | None = None) -> tuple:
    """(surfaces, scan, level, about): surfaces of a scroll, the newest if no
    scan is named, and the scan that they were predicted on, both at the level
    of the scan whose voxels are nearest to so many micrometres; and what is
    known of it."""
    found = surfaces_in(scroll, scan)
    scan, level = scan_of(found)
    about = volume_of(scroll, scan)
    if not about:
        raise LookupError(f"{scroll}: scan {scan}, which its surfaces were "
                          "predicted on, is not published")
    more = max(round(np.log2(pixel / about["voxel_size_um"])) - level, 0)
    return (f"{found.rpartition('/')[0]}/{more}",
            f"{about['volume']}{level + more}", level + more, about)


def number(file: str) -> str:
    """The scan that a published file belongs to, from its name."""
    return file.rstrip("/").rsplit("/", 1)[-1].split("-")[0]


def volume_of(scroll: str, scan: str) -> dict:
    """The CT volume of a scan, and what is known of it: {} if it is not
    published."""
    for folder in listing(f"{scroll}/volumes/"):
        size = re.search(rf"/{scan}-([\d.]+)um-[^/]*-masked\.zarr/$", folder)
        if size:
            break
    else:
        return {}
    normals = [OPEN_DATA + k for folder_ in listing(
        f"{scroll}/representations/predictions/lasagna/")
        if number(folder_) == scan for k in listing(folder_)
        if k.endswith(".lasagna.json")]
    return {"scan": scan, "volume": OPEN_DATA + folder,
            "voxel_size_um": float(size[1]),
            "normals": normals[-1] if normals else None}


def registration(scroll: str, one: str, other: str) -> Frame:
    """Published map from the voxels of one scan to those of another."""
    keys = [k for k in listing(f"{scroll}/transforms/", "")
            if k.endswith("/transform.json")]
    for source, target in ((one, other), (other, one)):
        for key in reversed(keys):
            if f"/{source}-to-{target}-" in key:
                xyz = np.array(json.loads(load(OPEN_DATA + key))
                               ["transformation_matrix"], float)[:3]
                frame = Frame(np.c_[xyz[::-1, 2::-1], xyz[::-1, 3]])
                return frame if source == one else frame.inverse()
    raise LookupError(f"{scroll}: no registration of scans {one} and {other} "
                      "is published")


def orientation(scroll: str, scan: str) -> tuple:
    """How a scan lies, from the catalogue: whether z runs from the top of
    the scroll to the bottom, and whether the axes are left-handed. None
    where the catalogue leaves it open."""
    samples = json.loads(gzip.decompress(
        load(OPEN_DATA + "metadata.json")))["samples"]
    found = samples.get(scroll, {}).get("volumes", {}).get(scan, {})
    found = found.get("properties", {})
    return (found.get("z_direction_is_top_to_bottom"),
            found.get("left_handed_coordinates"))
