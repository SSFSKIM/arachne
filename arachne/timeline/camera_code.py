"""The camera methods and display functions a scene's code replaced.

A scene can change how an engine camera draws without defining a camera
class of its own: it puts its own callable on the camera instance in place
of a method (``camera.project_points = shifted``), or it replaces a method
on one of the engine's camera classes (``ThreeDCamera.project_points =
shifted``). Either way the camera then runs the scene's code while it draws.
:func:`replaced_methods` finds both, from the camera alone, on the default
path (it imports no ``arachne_core``).

A class patch is told from what the class held when the engine was imported
(:mod:`~arachne.timeline.frozen`), so a patch made before the scene module
runs, or in another process, is found the same. Every method of the engine's
camera classes counts, not only those a draw is known to reach: a replaced
method a draw never calls costs a fallback, never a wrong frame.
"""

from __future__ import annotations

__all__ = [
    "Replaced",
    "as_the_engine_made",
    "display_funcs_rewired",
    "drawn_cameras",
    "engine_installed",
    "engine_override",
    "engine_own",
    "replaced_displays",
    "replaced_methods",
]

import contextlib
import types
import weakref
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

#: The attribute that marks a callable the engine itself puts on a camera
#: instance while it draws (live drawing's capture wrappers).
_ENGINE_OWN = "__arachne_engine_own__"


#: The functions the engine puts in the place of something of a camera's
#: while it draws (a display function in ``display_funcs``, a class's method
#: while the draw is traced), each with the object it stands over (``None``
#: for a member the class did not define). Found by the function object
#: itself, never by anything the function says about itself: a scene's
#: function can carry any attribute.
_OVERRIDES: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def engine_override(installed: Any, replaced: Any) -> Any:
    """``installed``, a function the engine puts in place of ``replaced``,
    recorded as the engine's: detection reads it as ``replaced``
    (:func:`_through`). Returns ``installed``.
    """
    _OVERRIDES[installed] = replaced
    return installed


@contextlib.contextmanager
def engine_installed(installed: Any, replaced: Any) -> Iterator[None]:
    """Within, ``installed`` is the engine's override of ``replaced``
    (:func:`engine_override`); it is none after.
    """
    engine_override(installed, replaced)
    try:
        yield
    finally:
        _OVERRIDES.pop(installed, None)


def _through(held: Any) -> Any:
    """What ``held`` stands over where the engine overrode it, however many
    overrides stand in a row; ``held`` itself otherwise. By the function
    object's identity alone.
    """
    while type(held) is types.FunctionType and held in _OVERRIDES:
        held = _OVERRIDES[held]
    return held


def engine_own(function: Any) -> Any:
    """``function``, marked as one the engine puts on a camera instance, so
    :func:`replaced_methods` does not count it as the scene's.
    """
    setattr(function, _ENGINE_OWN, True)
    return function


@dataclass(frozen=True)
class Replaced:
    """One camera method, or display function, the scene's code replaced."""

    #: The method's name.
    name: str
    #: ``"instance"``: the camera instance holds a callable of its own under
    #: the name. ``"class"``: an engine camera class holds something other
    #: than what it held when the engine was imported. ``"display_funcs"``:
    #: an entry of the camera's table of display functions, named
    #: ``display_funcs[Kind]``, is not the engine's own (or the table is
    #: not, named ``display_funcs``).
    form: Literal["instance", "class", "display_funcs"]
    #: The class whose method is replaced: the engine class patched, or the
    #: camera's own class for an instance callable or a display entry.
    owner: type
    #: What stands in the method's place now (``None`` where a class patch
    #: deleted it).
    method: Any

    @property
    def qualname(self) -> str:
        """``Owner.name``."""
        return f"{self.owner.__name__}.{self.name}"


def drawn_cameras(camera: Any) -> tuple[Any, ...]:
    """``camera`` and every camera a frame it draws is drawn with: a
    MultiCamera's display cameras (``image_mobjects_from_cameras``), and
    theirs in turn, each once. A display camera the scene's code changed
    changes the frame as much as the scene's camera would.
    """
    found: list[Any] = []
    stack = [camera]
    while stack:
        each = stack.pop(0)
        if each is None or any(each is seen for seen in found):
            continue
        found.append(each)
        displays = getattr(each, "__dict__", {}).get("image_mobjects_from_cameras", ())
        stack.extend(getattr(display, "camera", None) for display in displays)
    return tuple(found)


def replaced_methods(camera: Any) -> tuple[Replaced, ...]:
    """Every method of ``camera`` the scene's code replaced: class patches
    first (by class, then name), then instance callables (by name), then
    entries of its table of display functions (:func:`_replaced_displays`).
    Empty for a camera as the engine made it, and for anything that is no
    engine camera.
    """
    from arachne.camera.camera import Camera

    from .frozen import class_members, engine_class

    if not isinstance(camera, Camera):
        return ()
    kind = type(camera)
    found: list[Replaced] = []
    for klass in kind.__mro__:
        if not engine_class(klass):
            continue
        taken = class_members(klass)
        now = vars(klass)
        for name in sorted(set(now) | set(taken)):
            was, held = taken.get(name), _through(now.get(name))
            if held is not was and (callable(was) or callable(held)):
                found.append(Replaced(name, "class", klass, held))
    found.extend(
        Replaced(name, "instance", kind, value)
        for name, value in sorted(vars(camera).items())
        if callable(value)
        and not getattr(value, _ENGINE_OWN, False)
        and callable(getattr(kind, name, None))
    )
    found.extend(_replaced_displays(camera))
    return tuple(found)


#: The camera's display function for each kind of mobject, as
#: ``Camera.__init__`` makes them: the engine's method of that name, bound to
#: the camera; the one do-nothing function, the same for every camera, for
#: any other mobject (``None``: :func:`arachne.camera.camera.display_plain_mobjects`).
_DISPLAY_METHODS = {
    "VMobject": "display_multiple_vectorized_mobjects",
    "PMobject": "display_multiple_point_cloud_mobjects",
    "AbstractImageMobject": "display_multiple_image_mobjects",
    "Mobject": None,
}


def _is_display_plain(func: Any) -> bool:
    """Whether ``func`` is the engine's display of plain mobjects
    (:func:`arachne.camera.camera.display_plain_mobjects`), by identity with
    the function as its module defined it, frozen at import, and of the
    engine's own code: a camera made after scene code rebinds the module's
    name holds a function of its own, which is not it.
    """
    from arachne.camera import camera
    from arachne.timeline.frozen import engine_code

    return (
        type(func) is types.FunctionType
        and func is camera._ENGINE_PLAIN_DISPLAY
        and engine_code(func)
    )


def _engine_method(kind: type, name: str) -> Any:
    """The function the engine defined as ``name`` for the camera class
    ``kind``: the first engine class in its order that defines it, as it was
    when the engine was imported.
    """
    from .frozen import class_members, engine_class

    return next(
        (
            class_members(klass)[name]
            for klass in kind.__mro__
            if engine_class(klass) and name in class_members(klass)
        ),
        None,
    )


def replaced_displays(camera: Any) -> tuple[Replaced, ...]:
    """The entries of the display functions the scene's code replaced, on
    ``camera`` and every camera a frame it draws is drawn with
    (:func:`drawn_cameras`). The record of replaced camera code
    (``Record.camera_replaced``) holds methods only; what reads the picture's
    measures (the lint) asks here for these.
    """
    return tuple(
        found for each in drawn_cameras(camera) for found in _replaced_displays(each)
    )


def display_funcs_rewired(camera: Any) -> bool:
    """Whether ``camera.display_funcs`` holds anything other than what
    ``Camera.__init__`` puts there (:func:`_replaced_displays`), that is,
    any entry the scene's code replaced.
    """
    return bool(_replaced_displays(camera))


def _replaced_displays(camera: Any) -> list[Replaced]:
    """The entries of ``camera.display_funcs`` that are not the engine's own,
    named by kind (``display_funcs`` itself, whole, when its kinds are not
    the engine's); none when every one is. A live painter's own wrappers
    (:func:`engine_override`), installed while it describes the camera's
    captures, stand for the entries they wrap, so an entry the scene put
    under one is still the scene's.
    """
    from arachne.mobject.mobject import Mobject
    from arachne.mobject.types.image_mobject import AbstractImageMobject
    from arachne.mobject.types.point_cloud_mobject import PMobject
    from arachne.mobject.types.vectorized_mobject import VMobject

    own = vars(camera)
    funcs = own.get("display_funcs")
    kinds = {
        kind.__name__: kind
        for kind in (VMobject, PMobject, AbstractImageMobject, Mobject)
    }
    kind = type(camera)
    if not isinstance(funcs, dict) or set(funcs) != set(kinds.values()):
        return [Replaced("display_funcs", "display_funcs", kind, funcs)]
    changed = []
    for name, method in _DISPLAY_METHODS.items():
        func = funcs[kinds[name]]
        func = _through(func)
        # A plain function or bound method first, by its exact type: any
        # other object can answer the reads below as the engine's does and
        # still run its own code when called.
        if method is None:
            # The one do-nothing function, by identity: a wrapper can copy
            # its name and module, not be it.
            engine = _is_display_plain(func)
        else:
            # Bound to this camera, as the engine defined it: one bound to
            # another camera (a shallow copy shares the original's
            # dictionary) draws with that camera's settings, and one of a
            # class patched or subclassed runs code the engine did not make.
            engine = (
                type(func) is types.MethodType
                and func.__self__ is camera
                and func.__func__ is _engine_method(kind, method)
            )
        if not engine:
            changed.append(
                Replaced(f"display_funcs[{name}]", "display_funcs", kind, func)
            )
    return changed


@contextlib.contextmanager
def as_the_engine_made(cameras: Iterable[Any]) -> Iterator[None]:
    """Within, every method and display function of ``cameras`` the scene's
    code replaced (:func:`replaced_methods`) is the engine's again; after,
    each is what the scene left. A renderer that draws the plays it kept
    waiting, each recorded while its cameras ran the engine's code alone,
    draws them within, as they would have been drawn as they ran, whatever
    the script did to its cameras since.
    """
    undo: list[Callable[[], None]] = []
    try:
        for camera in cameras:
            tables = False
            for each in replaced_methods(camera):
                if each.form == "display_funcs":
                    if not tables:
                        tables = True
                        undo.append(_engine_displays(camera))
                elif each.form == "instance":
                    undo.append(_engine_instance(camera, each.name))
                else:
                    undo.append(_engine_member(each.owner, each.name))
        yield
    finally:
        for step in reversed(undo):
            step()


def _engine_member(klass: type, name: str) -> Callable[[], None]:
    """Put back what the engine class ``klass`` held as ``name``; the undoing."""
    from .frozen import class_members

    taken = class_members(klass)
    own = vars(klass)
    had, held = name in own, own.get(name)
    if name in taken:
        setattr(klass, name, taken[name])
    else:
        delattr(klass, name)

    def undo() -> None:
        if had:
            setattr(klass, name, held)
        elif name in vars(klass):
            delattr(klass, name)

    return undo


def _engine_instance(camera: Any, name: str) -> Callable[[], None]:
    """Take the callable the scene put on ``camera`` as ``name`` away; the
    undoing.
    """
    held = vars(camera).pop(name)

    def undo() -> None:
        vars(camera)[name] = held

    return undo


def _engine_displays(camera: Any) -> Callable[[], None]:
    """Give ``camera`` the table of display functions ``Camera.__init__``
    makes, in place of the one the scene's code changed, its plain entry
    running the code the engine compiled for it; the undoing, which puts
    that table back, the same object, and the entry's code as it was.
    """
    from arachne.camera.camera import _ENGINE_PLAIN_CODE, _ENGINE_PLAIN_DISPLAY
    from arachne.mobject.mobject import Mobject
    from arachne.mobject.types.image_mobject import AbstractImageMobject
    from arachne.mobject.types.point_cloud_mobject import PMobject
    from arachne.mobject.types.vectorized_mobject import VMobject

    kind = type(camera)
    kinds = {
        "VMobject": VMobject,
        "PMobject": PMobject,
        "AbstractImageMobject": AbstractImageMobject,
        "Mobject": Mobject,
    }
    table: dict[type, Any] = {}
    for name, method in _DISPLAY_METHODS.items():
        table[kinds[name]] = (
            _ENGINE_PLAIN_DISPLAY
            if method is None
            else types.MethodType(_engine_method(kind, method), camera)
        )
    own = vars(camera)
    had, held = "display_funcs" in own, own.get("display_funcs")
    own["display_funcs"] = table
    # The entry is one function every camera shares, so code the scene put
    # in it in place is in the table above too: the engine's goes back in.
    code = _ENGINE_PLAIN_DISPLAY.__code__
    _ENGINE_PLAIN_DISPLAY.__code__ = _ENGINE_PLAIN_CODE

    def undo() -> None:
        _ENGINE_PLAIN_DISPLAY.__code__ = code
        if had:
            own["display_funcs"] = held
        else:
            own.pop("display_funcs", None)

    return undo
