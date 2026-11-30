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
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from arachne import Camera, Scene, Square, tempconfig
from arachne.session import Session

from ..timeline.conftest import SMALL
from .lifetime_scenes import Counter, CounterOnePlay, CounterRaises, LiveCounter

SCENES = Path(__file__).parent / "lifetime_scenes.py"

FPS = 15
ROUTES = ["cairo", "ir_cairo", "core"]


def _route(draw_path: str) -> None:
    if draw_path != "cairo":
        pytest.importorskip("arachne_core")


def _settings(**settings: Any) -> dict[str, Any]:
    return {
        **SMALL,
        "frame_rate": FPS,
        "dry_run": True,
        "disable_caching": True,
        "progress_bar": "none",
        **settings,
    }


def _rendered(
    scene_class: type, then: Callable[[Any], object] | None = None, **settings: Any
) -> weakref.ref[Scene]:
    """A weak reference to a scene of ``scene_class`` once rendered under
    ``settings``, and handed to ``then`` after, nothing else of it kept:
    what it raised is let go of with it.
    """
    with tempconfig(_settings(**settings)):
        scene = scene_class()
        ref = weakref.ref(scene)
        raised = None
        try:
            scene.render()
        except RuntimeError as error:
            raised = str(error)
        if then is not None:
            then(scene)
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


@pytest.mark.parametrize("draw_path", ["ir_cairo", "core"])
def test_a_closed_session_lets_go_of_its_scene(draw_path):
    """A session draws its frames from the record after the scene ran, with
    painters of its own: closed, it lets go of them, and of the scene.
    """
    _route(draw_path)
    _let_go(_session_closed("Counter", draw_path=draw_path))


def _session_closed(scene: str, **settings: Any) -> weakref.ref[Scene]:
    """A weak reference to the scene a session of ``scene`` held, once it
    drew a frame and was closed.
    """
    session = Session.open(
        SCENES, scene, config={**SMALL, "frame_rate": FPS, **settings}
    )
    try:
        session.frame(Fraction(1, 10))
        ref = weakref.ref(session.scene)
    finally:
        session.close()
    return ref


@pytest.mark.parametrize(
    "scene_class", [Counter, LiveCounter], ids=lambda c: c.__name__
)
@pytest.mark.parametrize("draw_path", ROUTES)
def test_a_draw_after_its_render_lets_go_of_the_scene(draw_path, scene_class):
    """A draw outside any render or session (the scene as its script left
    it, drawn again once its render returned) holds its painters for that
    draw alone.
    """
    _route(draw_path)
    _let_go(
        _rendered(
            scene_class,
            then=lambda scene: scene.renderer._draw_final(scene),
            draw_path=draw_path,
        )
    )


@pytest.mark.parametrize("draw_path", ["ir_cairo", "core"])
def test_a_closed_session_made_of_a_rendered_scene_lets_go_of_it(draw_path):
    """A session made of a scene already rendered, opened from no file,
    owns the painters its frames are drawn with as an opened one does.
    """
    _route(draw_path)
    with tempconfig(_settings(draw_path=draw_path)):
        ref = _made_session_closed(draw_path)
    _let_go(ref)


def _made_session_closed(draw_path: str) -> weakref.ref[Scene]:
    """A weak reference to a rendered scene held by a session made of it,
    once it drew a frame and was closed.
    """
    scene = Counter()
    scene.render()
    record = scene._arachne_timeline.record
    assert record is not None
    session = Session(
        scene,
        record,
        types.ModuleType("rendered_counter"),
        scene._arachne_timeline,
        draw_path=draw_path,
    )
    ref = weakref.ref(scene)
    del scene, record
    try:
        session.frame(Fraction(1, 10))
    finally:
        session.close()
    return ref


@pytest.mark.parametrize("draw_path", ["ir_cairo", "core"])
def test_a_closed_painter_lets_go_of_what_it_drew(draw_path):
    """Closed, a painter's stream holds none of what it drew, though the
    painter itself is kept, whatever registry holds it or not; what it sent
    stays.
    """
    _route(draw_path)
    painter, square = _painted_square(draw_path)
    gc.collect()
    assert square() is not None, "an open stream holds what it drew"
    painter.close()
    gc.collect()
    assert square() is None
    assert painter.frames == 1
    assert painter.stream._held


def _painted_square(draw_path: str) -> tuple[Any, weakref.ref[Square]]:
    """A painter of ``draw_path`` that drew one frame of a square, made
    apart from any registry, and a weak reference to the square.
    """
    from arachne.frame_ir.painter import painter_class

    with tempconfig(SMALL):
        camera = Camera()
        square = Square()
        painter = painter_class(draw_path)()
        painter.paint(camera, [("moving", [square])], roots=[square])
    return painter, weakref.ref(square)


@pytest.mark.parametrize("draw_path", ["ir_cairo", "core"])
def test_a_drawing_whose_restore_fails_leaves_no_owner_and_lets_go_of_the_scene(
    draw_path,
):
    """A drawing outside any owner that fails while it gives the shown
    mobjects back what they held lets go of its painters all the same: no
    owner is left for a later render to join.
    """
    from arachne.frame_ir.painter import owner_entered

    _route(draw_path)
    with tempconfig(_settings(draw_path=draw_path)):
        ref, raised = _drawn_failing_restore()
    assert raised == "restoring failed"
    assert not owner_entered()
    _let_go(ref)


def _drawn_failing_restore() -> tuple[weakref.ref[Scene], str | None]:
    """A rendered scene's final frame drawn again, outside any owner, by a
    drawing whose restore of a shown mobject raises; what it raised.
    """
    from arachne.timeline.draw import Drawing

    class Failing:
        def install(self, mob: Any) -> None:
            raise RuntimeError("restoring failed")

    scene = Counter()
    scene.render()
    record = scene._arachne_timeline.record
    assert record is not None
    raised = None
    try:
        with Drawing(record) as drawing:
            drawing.final()
            drawing._saved[-1] = (None, Failing())
    except RuntimeError as error:
        raised = str(error)
    return weakref.ref(scene), raised
