"""What a kit is made from, and the volume it is made for."""

from __future__ import annotations

import numpy as np

from . import bucket
from .frame import Frame, Umbilicus
from .volume import Volume


class Source:
    """Surfaces and centre line of a scroll, and the way from the voxels of
    the surfaces to those of the volume a spiral will be fitted in.

    Published surfaces are fitted in the scan they were predicted on, at the
    same level. If the published centre line was drawn in another scan, that
    one is taken, at the level with voxels of about the same size: the
    published normals of the sheets are there as well. If a centre line is
    given that says which scan it belongs to, the surfaces of that are taken.
    """

    def __init__(self, scroll=None, surfaces=None, umbilicus=None, scale=1.0,
                 voxel_size=None):
        if not (surfaces and umbilicus):
            if not scroll:
                raise SystemExit(
                    "name a scroll, or give --surfaces and --umbilicus")
            try:
                found = bucket.published(scroll) if not umbilicus else (
                    bucket.surfaces_in(scroll, bucket.drawn_in(umbilicus)),
                    None)
            except LookupError as error:
                raise SystemExit(str(error))
        self.scroll = scroll
        self.surfaces = surfaces or found[0]
        self.umbilicus = umbilicus or found[1]
        self.volume = Volume(self.surfaces)
        self.scan = {}
        self.level = None
        #: The published scan that the surfaces were predicted on, and at
        #: which level: they are in its voxels.
        self.predicted_on = None
        self.frame = Frame.scaled(scale)
        self.shape = [int(round(n * scale)) for n in self.volume.shape]
        known = bucket.scan_of(self.surfaces) if scroll else None
        if known:
            self.scan = bucket.volume_of(scroll, known[0])
            self.level = known[1] - int(round(np.log2(scale)))
            if self.scan:
                self.predicted_on = self.scan["volume"].rstrip("/"), known[1]
        self.centre = Umbilicus(self.umbilicus, self.volume.shape)
        if known and not umbilicus:
            drawn = bucket.number(self.umbilicus)
            if drawn != known[0]:
                self._elsewhere(drawn, *known)
        self.voxel_size = voxel_size or (
            round(self.scan["voxel_size_um"] * 2 ** self.level, 4)
            if self.scan else None)

    def _elsewhere(self, drawn, scan, level):
        """Take the scan that the centre line was drawn in."""
        one = self.scan["voxel_size_um"] * 2 ** level
        self.scan = bucket.volume_of(self.scroll, drawn)
        self.level = int(round(np.log2(one / self.scan["voxel_size_um"])))
        self.frame = Frame.scaled(2 ** level).then(
            bucket.registration(self.scroll, scan, drawn)).then(
            Frame.scaled(2.0 ** -self.level))
        self.shape = list(Volume(self.fitted).shape)
        self.centre = Umbilicus(self.umbilicus, self.shape).moved(
            self.frame.inverse())

    @property
    def fitted(self) -> str | None:
        """The volume to fit in, if it is a published one."""
        return self.scan and f"{self.scan['volume']}{self.level}" or None

    def orientation(self):
        """The catalogue's word on how the volume to fit in lies."""
        if not self.scan:
            return None, None
        return bucket.orientation(self.scroll, self.scan["scan"])
