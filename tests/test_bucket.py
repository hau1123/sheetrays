"""Which volumes of a scroll are taken, from a small bucket in the same order
as the published one."""

import json

import pytest

from sheetrays import bucket

OLD, NEW = "20250820131727", "20260319130212"
HELD = {
    "S/representations/predictions/surfaces/": [
        f"S/representations/predictions/surfaces/{OLD}-surface-m7-L1-th0.2"
        ".zarr/",
        f"S/representations/predictions/surfaces/{NEW}-surface-m7-L2-th0.2"
        ".zarr/",
        f"S/representations/predictions/surfaces/{NEW}-something-else.zarr/"],
    "S/representations/umbilicus/": [
        f"S/representations/umbilicus/{OLD}-umbilicus.json"],
    "S/volumes/": [
        f"S/volumes/{OLD}-4.683um-1.2m-116keV-masked.zarr/",
        f"S/volumes/{NEW}-2.4um-0.2m-78keV-masked.zarr/"]}


@pytest.fixture(autouse=True)
def held(monkeypatch):
    monkeypatch.setattr(bucket, "listing", lambda prefix, delimiter="/":
                        HELD.get(prefix, []))


def test_surfaces_of_a_scan_or_the_newest():
    assert f"/{NEW}-surface" in bucket.surfaces_in("S", None)
    assert f"/{OLD}-surface" in bucket.surfaces_in("S", OLD)
    with pytest.raises(LookupError, match="of scan 1"):
        bucket.surfaces_in("S", "1")
    with pytest.raises(LookupError, match="T has no m7 surfaces$"):
        bucket.surfaces_in("T", None)


def test_both_volumes_at_about_the_same_size_of_voxel():
    surfaces, scan, level, about = bucket.coarse("S", 19)
    assert surfaces.endswith("-m7-L2-th0.2.zarr/1") and level == 3
    assert scan == about["volume"] + "3" and about["scan"] == NEW
    surfaces, scan, level, about = bucket.coarse("S", 19, OLD)
    assert surfaces.endswith("-m7-L1-th0.2.zarr/1") and level == 2
    assert scan == about["volume"] + "2" and about["voxel_size_um"] == 4.683


def test_a_scroll_without_a_centre_line_says_what_to_do(monkeypatch):
    assert bucket.published("S") == (bucket.surfaces_in("S", OLD),
                                     bucket.umbilici_of("S")[0])
    monkeypatch.setitem(HELD, "S/representations/umbilicus/", [])
    with pytest.raises(LookupError, match="sheetrays centre"):
        bucket.published("S")


@pytest.mark.parametrize("about, scan", (
    ({"volume": f"{OLD}-4.683um-1.2m-116keV-masked.zarr"}, OLD),
    ({"source_volume": f"s3://b/S/volumes/{NEW}-2.4um-masked.zarr/"}, NEW),
    ({}, None)))
def test_the_scan_that_a_line_belongs_to(tmp_path, about, scan):
    file = tmp_path / "line.json"
    file.write_text(json.dumps({"control_points": [], "metadata": about}))
    assert bucket.drawn_in(str(file)) == scan
