"""A rendered scene is let go of once its render ends.

The painters that turn a scene's frames into XF (``painter.painter_for``, by
record, and ``live.live``, by camera) are kept per process while the scene
draws, and a painter's stream holds the mobjects it drew. A mobject whose
updater closes over the scene reaches the scene, its record and its camera:
a registry keyed by either, kept past the render, would keep the whole
scene. However the render ends, and on every draw path, the scene is freed
by one collection after it.
"""

from __future__ import annotations

import gc
import sys
import types
import weakref
from typing import Any

import pytest

from arachne import RIGHT, DecimalNumber, Line, Scene, tempconfig

from ..timeline.conftest import SMALL

FPS = 15
ROUTES = ["cairo", "ir_cairo", "core"]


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


def _route(draw_path: str) -> None:
    if draw_path != "cairo":
        pytest.importorskip("arachne_core")


def _rendered(scene_class: type, **settings: Any) -> weakref.ref[Scene]:
    """A weak reference to a scene of ``scene_class`` once rendered under
    ``settings``, nothing else of it kept: what it raised is let go of with
    it.
    """
    with tempconfig(
        {
            **SMALL,
            "frame_rate": FPS,
            "dry_run": True,
            "disable_caching": True,
            "progress_bar": "none",
            **settings,
        }
    ):
        scene = scene_class()
        ref = weakref.ref(scene)
        raised = None
        try:
            scene.render()
        except RuntimeError as error:
            raised = str(error)
    if scene_class is CounterRaises:
        assert raised == "the scene raises partway"
    else:
        assert raised is None
    return ref


def _let_go(ref: weakref.ref[Scene]) -> None:
    """The scene ``ref`` refers to is freed by one collection; failing that,
    the failure names what holds it.
    """
    gc.collect()
    scene = ref()
    if scene is None:
        return
    path = _holders(scene)
    del scene
    pytest.fail(f"the scene outlived its render, held by:\n{path}")


def _holders(target: object) -> str:
    """The shortest chain of references from a module's namespace, or a
    running frame, to ``target``: each holder, outermost first, with how it
    holds the next.
    """
    modules = {
        id(vars(module)): name
        for name, module in list(sys.modules.items())
        if isinstance(module, types.ModuleType)
    }
    here = sys._getframe()
    # What this search itself holds, which refers to what it searches.
    mine = {id(here)}
    found: dict[int, object] = {id(target): target}
    toward: dict[int, int] = {}
    mine |= {id(found), id(toward)}
    level = [target]
    end: tuple[str, int] | None = None
    while level and end is None and len(found) < 200_000:
        mine.add(id(level))
        following: list[object] = []
        mine.add(id(following))
        for each in level:
            referrers = gc.get_referrers(each)
            mine.add(id(referrers))
            for holder in referrers:
                key = id(holder)
                if key in mine or key in found:
                    continue
                if isinstance(holder, types.FrameType):
                    if holder.f_code.co_filename == __file__:
                        continue
                    end = (f"a running frame of {holder.f_code.co_qualname}", id(each))
                    break
                found[key] = holder
                toward[key] = id(each)
                if key in modules:
                    end = (f"module {modules[key]}", key)
                    break
                following.append(holder)
            del referrers
            if end is not None:
                break
        level = following
    if end is None:
        return "  (no chain from a module or a frame found)"
    what, at = end
    lines = [f"  {what}"]
    if not what.startswith("module"):
        lines.append(f"  -> {_named(found[at])}")
    while at != id(target):
        held = toward[at]
        lines.append(f"  -> {_how(found[at], found[held])}{_named(found[held])}")
        at = held
    return "\n".join(lines[:60])


def _how(holder: object, held: object) -> str:
    """How ``holder`` holds ``held``: its key, index or attribute, if any."""
    entries: list[tuple[Any, Any]] = []
    if isinstance(holder, dict):
        entries = list(holder.items())
    elif isinstance(holder, (list, tuple)):
        entries = list(enumerate(holder))
    else:
        entries = list(getattr(holder, "__dict__", {}).items())
        for kind in type(holder).__mro__:
            slots = vars(kind).get("__slots__", ())
            for slot in (slots,) if isinstance(slots, str) else slots:
                entries.append((slot, getattr(holder, slot, None)))
    for key, value in entries:
        if value is held:
            return f"[{repr(key)[:80]}] "
        if key is held:
            return "[a key] "
    return ""


def _named(held: object) -> str:
    kind = type(held)
    name = getattr(held, "__qualname__", None)
    if isinstance(held, (types.FunctionType, types.MethodType)) and name:
        return f"{kind.__name__} {name}"
    return f"{kind.__module__}.{kind.__qualname__}"


@pytest.mark.parametrize("draw_path", ROUTES)
def test_a_rendered_scene_is_let_go_of(draw_path):
    _route(draw_path)
    _let_go(_rendered(Counter, draw_path=draw_path))


@pytest.mark.parametrize("draw_path", ROUTES)
def test_a_scene_drawn_as_it_runs_is_let_go_of(draw_path):
    _route(draw_path)
    _let_go(_rendered(LiveCounter, draw_path=draw_path))


@pytest.mark.parametrize("draw_path", ROUTES)
def test_a_render_that_raises_lets_go_of_its_scene(draw_path):
    _route(draw_path)
    _let_go(_rendered(CounterRaises, draw_path=draw_path))


@pytest.mark.parametrize("draw_path", ROUTES)
def test_a_render_drawn_once_its_scene_ran_lets_go_of_it(tmp_path, draw_path):
    """Asked for workers, a render draws its plays once the scene has run
    (here in its own process: one play to draw), its camera mapping paths
    around the centre its first path draw froze (``timeline.mapping``).
    """
    _route(draw_path)
    ref = _rendered(
        CounterOnePlay,
        draw_path=draw_path,
        dry_run=False,
        media_dir=str(tmp_path),
        render_workers=2,
        format="mp4",
        video_codec="png",
        pixel_format="rgb24",
    )
    _let_go(ref)
