"""Scenes whose updaters close over the scene (``test_painter_lifetime``),
opened in a session from this file too: it imports nothing of the tests.
"""

from __future__ import annotations

from typing import Any

from arachne import RIGHT, DecimalNumber, Line, Scene


class OwnLine(Line):
    """A line whose stroke width is read through the scene's own code (which
    only hands it on): a scene with one is drawn as it runs (``LiveFrames``).
    """

    def get_stroke_width(self, background=False):
        return super().get_stroke_width(background)


class Counter(Scene):
    """A number counting the scene's time: its updater closes over the scene."""

    def construct(self):
        number = DecimalNumber(0)
        number.add_updater(lambda m: m.set_value(float(self.time)))
        self.add(number, *self.beside())
        self.play(number.animate.shift(RIGHT), run_time=0.2)
        self.wait(0.2)

    def beside(self) -> tuple[Any, ...]:
        return ()


class LiveCounter(Counter):
    """:class:`Counter` drawn as the scene runs."""

    def beside(self) -> tuple[Any, ...]:
        return (OwnLine(),)


class CounterRaises(Counter):
    """:class:`Counter`, raising once its frames are drawn."""

    def construct(self):
        super().construct()
        raise RuntimeError("the scene raises partway")


class CounterOnePlay(Scene):
    """:class:`Counter`'s number in one play: a render asking for workers
    draws its frames in its own process once the scene has run.
    """

    def construct(self):
        number = DecimalNumber(0)
        number.add_updater(lambda m: m.set_value(float(self.time)))
        self.add(number)
        self.play(number.animate.shift(RIGHT), run_time=0.4)
