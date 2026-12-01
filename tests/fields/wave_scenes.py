"""Scenes the waves' tests execute."""

from __future__ import annotations

from arachne import (
    LEFT,
    RIGHT,
    FieldPicture,
    Formula,
    Packet,
    PlaneWave,
    RadialWave,
    Scene,
    StandingWave,
    T,
    X,
    sin,
)
from arachne.mobject.three_d.coloring import ScaleColoring

#: Two waves from points 2 apart, 0.4 long, 2 a second, the left one named.
LEFT_RIPPLE = RadialWave(center=LEFT, wavelength=0.4, frequency=2, name="left")
RIGHT_RIPPLE = RadialWave(center=RIGHT, wavelength=0.4, frequency=2)


def _height(wave) -> Formula:
    return Formula(dimension=2, h=wave, units={"h": "u"})


class Speeds(Scene):
    """Pictures of a travelling wave, a standing wave, a packet, a wave from
    a point, two waves from points and their sum, a formula with no wave,
    and each channel of a formula with a named wave in each of two
    channels; each eight by four cells over 2 by 1 units; for 2 s.
    """

    def construct(self):
        def picture(source):
            return FieldPicture(source, "h", (-1, 1), (-0.5, 0.5), resolution=(16, 8))

        travelling = picture(_height(PlaneWave(wavelength=2, speed=1.5)))
        standing = picture(_height(StandingWave(wavelength=2, frequency=0.75)))
        packet = picture(
            _height(Packet(wavelength=0.5, phase_speed=2, group_speed=1, width=0.4))
        )
        ripple = picture(_height(RadialWave(wavelength=0.4, frequency=2)))
        left = picture(_height(LEFT_RIPPLE))
        right = picture(_height(RIGHT_RIPPLE))
        pair = picture(_height(LEFT_RIPPLE) + _height(RIGHT_RIPPLE))
        still = picture(_height(sin(X - T)))
        both = Formula(
            dimension=2,
            a=PlaneWave(wavelength=1, speed=2, name="alpha"),
            b=RadialWave(wavelength=0.5, frequency=3, name="beta"),
            units={"a": "u", "b": "u"},
        )
        first = FieldPicture(both, "a", (-1, 1), (-0.5, 0.5), resolution=(8, 4))
        second = FieldPicture(both, "b", (-1, 1), (-0.5, 0.5), resolution=(8, 4))
        self.add(travelling, standing, packet, ripple, left, right, pair, still)
        self.add(first, second)
        self.wait(2)


# The frame scenes, drawn at 800 by 400 pixels: 50 pixels a unit, the frame
# 16 by 8 units. A picture over x from -7 to 7 and y from -1 to 1 at 700 by
# 100 cells puts one cell on each pixel, its centre on the pixel's.

#: The pixels a frame scene is drawn at, and the picture over them.
FRAME = {"pixel_width": 800, "pixel_height": 400, "frame_width": 16, "frame_height": 8}
BOX = ((-7, 7), (-1, 1))
CELLS = (700, 100)
#: Black at the least value, white at the greatest.
GREY = ("#000000", "#FFFFFF")


def _grey_picture(source, amplitude: float) -> FieldPicture:
    return FieldPicture(
        source,
        "h",
        *BOX,
        resolution=CELLS,
        coloring=ScaleColoring(GREY, range=(-amplitude, amplitude)),
    )


#: A plane wave 2 long moving right at 1.5 a second: its crest at 0 at time
#: 0 is at 1.5 t.
CREST = PlaneWave(wavelength=2, speed=1.5)
#: A packet 0.5 long whose crests move at 2 a second and whose envelope,
#: 0.5 wide and at -3 at time 0, moves at 1.
PACKET = Packet(
    wavelength=0.5, phase_speed=2, group_speed=1, width=0.5, center=(-3, 0, 0)
)
#: Two waves from points 1.2 apart, 3 below the picture's middle, 0.4 long,
#: once a second.
SOURCES = ((-0.6, -3.0, 0.0), (0.6, -3.0, 0.0))
SLITS = tuple(RadialWave(center=c, wavelength=0.4, frequency=1) for c in SOURCES)


class Crest(Scene):
    """A plane wave's picture, in grey, for 3 s."""

    def construct(self):
        self.add(_grey_picture(_height(CREST), 1.0))
        self.wait(3)


class PacketPeak(Scene):
    """A packet's picture, in grey, for 3 s."""

    def construct(self):
        self.add(_grey_picture(_height(PACKET), 1.0))
        self.wait(3)


class Interference(Scene):
    """The picture of the sum of two waves from points, in grey, for 1 s."""

    def construct(self):
        self.add(_grey_picture(_height(SLITS[0]) + _height(SLITS[1]), 2.0))
        self.wait(1)
