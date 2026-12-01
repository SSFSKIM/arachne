"""Scenes the caches' tests execute: the engine's ``moving-bump`` cache
(:mod:`arachne.assets.fixtures.caches`) drawn by the field drawings.

The frame scenes are drawn at 800 by 400 pixels: 50 pixels a unit, the frame
16 by 8 units. A picture over x from -7 to 7 and y from -1 to 1 at 700 by
100 cells puts one cell on each pixel, its centre on the pixel's, in grey
from black at 0 to white at 1.
"""

from __future__ import annotations

from arachne import CacheSource, FieldPicture, FieldVectors, Scene
from arachne.mobject.three_d.coloring import ScaleColoring

#: The pixels a frame scene is drawn at.
FRAME = {
    "pixel_width": 800,
    "pixel_height": 400,
    "frame_width": 16,
    "frame_height": 8,
}
GREY = ScaleColoring(["#000000", "#ffffff"], range=(0, 1))


def _picture(**clock) -> FieldPicture:
    return FieldPicture(
        CacheSource("fixture:moving-bump"),
        "density",
        (-7, 7),
        (-1, 1),
        resolution=(700, 100),
        coloring=GREY,
        **clock,
    )


class BumpPicture(Scene):
    """The bump's density in grey for the cache's 4 s."""

    def construct(self):
        self.add(_picture())
        self.wait(4)


class BumpArrows(Scene):
    """The bump's flux as arrows on feet half a unit apart (every fifth
    sample of the cache's grid), for 2 s.
    """

    def construct(self):
        arrows = FieldVectors(
            CacheSource("fixture:moving-bump"),
            "flux",
            (-6, 6),
            (-1, 1),
            step=0.5,
            bands=8,
        )
        self.add(arrows)
        self.arrows = arrows
        self.wait(2)


class SlowBump(Scene):
    """The bump at half speed, brought in at scene second 1 starting there:
    its 4 s of cache time run to scene second 9.
    """

    def construct(self):
        self.wait(1)
        self.add(_picture(start=1, rate=0.5))
        self.wait(8)


class RunsPastTheCache(Scene):
    """The bump for one tick longer than the cache's 4 s."""

    def construct(self):
        self.add(_picture())
        self.wait(4 + 1 / 60)  # @past-the-cache


class StartsBeforeTheCache(Scene):
    """A picture whose clock puts cache time 0 at scene second 1, made at 0."""

    def construct(self):
        cache = CacheSource("fixture:moving-bump")
        made = FieldPicture(cache, "density", (-7, 7), (-1, 1), start=1)  # @before
        self.add(made)
        self.wait(1)


class HeldOnALastStep(Scene):
    """The bump stopped at cache second 3, then shown for 3 s more."""

    def construct(self):
        picture = _picture()
        self.add(picture)
        self.wait(3)
        picture.running = False
        self.wait(3)
