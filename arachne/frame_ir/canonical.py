"""Canonical float inputs: every geometric float the core receives, snapped
to a grid the camera sets.

The core draws the same frame from the same bytes on every machine (no fused
multiply-add, transcendental functions from the pure-Rust ``libm``). What it
is handed is not so: the geometry a scene computes with numpy's vectorised
loops (trigonometry, matrix products) differs between CPUs in its last bits,
and the core decides by comparison (depth order at a sub-sample, which
resolve a pixel takes, a plane's choice), so a difference of one ulp moves
whole pixels. Snapped, two machines' values agree unless a grid boundary lies
between them, with probability about ``|difference| / grid`` per value.

A value is snapped as ``round(x / grid) * grid``: the grid is a power of
two, so each step is exact IEEE arithmetic and gives the same bits on every
machine (``-0.0`` is made ``0.0``). Positions (scene units) are snapped to
the **input grid** (:func:`input_grid`): ``2^(e - 9)`` for ``e`` the binary
exponent of the scene units one pixel spans, ``u = frame_width /
(pixel_width * zoom)``, so a pixel holds 256 to 512 steps whatever the
camera's zoom. The grid is the finest any camera that sees the geometry
needs: the scene's camera and each display's (a sub-frame's view). When a
frame's grid differs from the last frame's, every shape and record held is
snapped again, from the values the scene made, so a snapped value is the
same function of its value and the frame's grid whatever frames came
before. A view's scales (its frame width and height, its zoom) keep
:data:`SCALE_BITS` significant bits whatever their magnitude
(:func:`relative`), so a frame zoomed to a millionth of a unit keeps its
size and the grid it sets; the grid is read from them. Dimensionless values
(angles, the linear part of an affine, interpolation parameters) are snapped
to :data:`RATIO_GRID`. Colours,
widths, opacities, z-indices and the camera's constants are not geometry the
scene computes: they reach the core as given. Every field is classified
here; a field this module does not know is refused, so nothing reaches the
core unsnapped by being new.

Whether a path is flat is decided before its points are snapped, by the
core's own rules on the values as made (``Stream.planes`` on a stream of the
unsnapped deltas), and carried with the snapped record as its ``planes``:
snapped, the points of a slightly curved face and of a flat one can be the
same points. So is what CE's lighting derives from nearby points: the
normals each shaded path is lit by at its two lit corners
(``Stream.normals``, decided for the frame's grid), carried as the record's
``normals`` and snapped to :data:`RATIO_GRID`. On a finely sampled curve
that normal is the cross product of two nearly opposite chords, which the
snap's step would turn by tens of degrees. The view carries the grid as its
``input_grid`` (XF 1.2). So are a stroked path's miter joins: Cairo decides
each from slopes between CE's points rounded to its 24.8 fixed point, which a
control arm a few 1/256 px long or a turn near the miter limit leaves to the
last bits the snap moves (:mod:`.joins`); a path with such a join carries
Cairo's decisions as its ``joins`` (XF 1.4).

The light the core draws in is the writer's to state (``light``, the
view's ``light_model`` on a 3D camera). Under the soft light the normals a
path is lit by are its own (flat where it lies on a plane), and a face
group's faces are lit at their four corners by normals smooth across its
surface's grid, welded at a closed seam and joined at a pole: decided by the
core on the values as made (``Stream.corner_normals``), carried as the
record's ``corner_normals`` (XF 1.6) and snapped to :data:`RATIO_GRID`.
Under CE's light (``light`` ``None``, the default) the view states none and
nothing of the soft light is decided or written.

Whether a path's cubics join and whether its subpaths close are decided by
the core on the snapped points, by CE's point-equality rule (each coordinate
within ``1e-6 + 1e-5 * |b|``). A comparison is sensitive only at its
threshold: a snap moves each point at most ``g / 2``, so a gap moves at most
``g``, and only a gap made within ``g`` of the tolerance can be decided
otherwise (near the origin, where the tolerance is under ``g``, a gap of up
to about ``g`` that CE leaves open can be closed). Content keeps far from it
(joins are copies of one point, closed ends a float's noise apart, breaks
pixels apart), and :data:`point_equality_disagreements` records every
boundary decided otherwise, so the test suite finds any that does not. Only
the tests read it: a snap measures (:data:`MEASURE`) when the test session
turns measuring on, and production does not.

Only the core's inputs are snapped (:class:`~.core_painter.CorePainter`'s
records as the core reads them). What Cairo draws stays what it draws from
the scene's own values: the overlay over the core's frame, display pictures
included, and frames on ``ir_cairo``. Cairo needs no snap (its 24.8 fixed
point is its own grid), and a snapped input would move its pixels: its scan
conversion is not continuous in its input.
"""

from __future__ import annotations

__all__ = [
    "POSITION_GRID",
    "RATIO_GRID",
    "SCALE_BITS",
    "Canonical",
    "canonical_order",
    "frame_grid",
    "input_grid",
    "joinless",
    "path_joins",
    "places_joins",
    "projects_joins",
    "relative",
    "shades",
    "snap",
]

import contextlib
import dataclasses
import math
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from typing import Any

import numpy as np

from .joins import joins as cairo_joins
from .joins import matrix as cairo_matrix
from .xf import Delta, Record, Shape

#: The fixed grid of positions that order, not place: the camera's depth
#: sort keys, but where the frame's grid is finer (:func:`canonical_order`);
#: and the grid of a frame no view sees.
POSITION_GRID = 2.0**-16
#: The grid dimensionless values are snapped to.
RATIO_GRID = 2.0**-24
#: The significant bits a view's scales (frame width and height, zoom) keep,
#: relative to their own magnitude (:func:`relative`).
SCALE_BITS = 24
#: How far below the pixel's binary exponent the input grid sits.
_STEPS_EXPONENT = 9

#: The record kinds that draw paths, whose flatness is decided before the
#: snap.
_PATH_KINDS = ("path", "face_group", "instances")

#: A way a record draws a shape's points (:func:`_way`): as that many paths
#: in equal runs, or as paths split at those indices.
Way = int | tuple[int, ...]


def _way(record: Record) -> Way:
    """How ``record`` draws its shape's points: a face group as its faces,
    each its own run (to its face end, or one of equal runs where it states
    none); anything else as the points whole.
    """
    if record.kind != "face_group":
        return 1
    ends = record.fields.get("face_ends")
    if ends is None:
        return len(record.fields["uv"])
    return tuple(int(end) for end in ends[:-1])


def snap(values: Any, grid: float) -> Any:
    """``values`` (a number, a sequence or an array) on ``grid``, as given:
    a float for a number, a tuple of floats for a tuple, an array for any
    other sequence.
    """
    found = np.round(np.asarray(values, dtype=np.float64) / grid) * grid + 0.0
    if isinstance(values, (int, float, np.floating)):
        return float(found)
    if isinstance(values, tuple):
        return tuple(float(v) for v in found.ravel())
    return found


def relative(values: Any) -> Any:
    """``values`` (a number or a tuple) kept to :data:`SCALE_BITS`
    significant bits, as given: exact (``frexp`` and ``ldexp`` move only the
    exponent), and a scale keeps its precision however small it is.
    """
    mantissa, exponent = np.frexp(np.asarray(values, dtype=np.float64))
    found = np.ldexp(np.round(mantissa * 2.0**SCALE_BITS) / 2.0**SCALE_BITS, exponent)
    found = found + 0.0
    if isinstance(values, tuple):
        return tuple(float(v) for v in found.ravel())
    return float(found)


def input_grid(views: Sequence[Mapping[str, Any]]) -> float:
    """The grid positions seen through ``views`` are snapped to: the finest
    of each view's ``2^(e - 9)``, ``e`` the binary exponent (``math.frexp``,
    exact) of the scene units its pixel spans, read from its frame width
    and zoom kept to :data:`SCALE_BITS` bits (:func:`relative`). This is the
    one function that decides the grid: every snap of a frame reads it.
    """
    found = math.inf
    for view in views:
        width = relative(float(view["frame_width"]))
        zoom = relative(float(view.get("zoom", 1.0)))
        span = width / (int(view["pixel_width"]) * zoom)
        if not (span > 0 and math.isfinite(span)):
            continue
        _, exponent = math.frexp(span)
        found = min(found, math.ldexp(1.0, exponent - _STEPS_EXPONENT))
    return POSITION_GRID if found == math.inf else found


def frame_grid(camera: Any) -> float:
    """The grid of a frame ``camera`` draws: :func:`input_grid` over its view
    and each display camera's, that one at the pixel width a MultiCamera's
    capture sizes it to (``MultiCamera.update_sub_cameras``, which keeps its
    frame width). Decided once per frame by the drawing, before it sorts or
    describes anything, and handed to :func:`canonical_order` and to each
    Canonical of the frame (:attr:`Canonical.frame_grid`).
    """
    from .extract import view_values
    from .live import _view_kind

    views = [view_values(camera, _view_kind(camera))]
    for display in vars(camera).get("image_mobjects_from_cameras", ()):
        view = view_values(display.camera, _view_kind(display.camera))
        if hasattr(camera, "update_sub_cameras"):
            width = camera.pixel_array.shape[1]
            view["pixel_width"] = int(width * display.width / camera.frame_width)
        views.append(view)
    return input_grid(views)


@contextlib.contextmanager
def canonical_order(camera: Any, grid: float | None) -> Iterator[None]:
    """Within: ``camera``, and each display camera it draws through, sorts
    what it draws by depth on keys snapped to the finer of the frame's
    ``grid`` (:func:`frame_grid`) and :data:`POSITION_GRID`
    (``ThreeDCamera``'s ``get_mobjects_to_display``): the order is the
    core's input too, and a near-tie in it is taken as a tie, which the sort
    keeps in the order it was handed. Wherever the frame's grid is no finer
    than :data:`POSITION_GRID` the keys are those of that grid alone; a deep
    zoom's keys follow its grid down.
    """
    from arachne.timeline.camera_code import drawn_cameras

    keys = POSITION_GRID if grid is None else min(grid, POSITION_GRID)
    cameras = [each for each in drawn_cameras(camera) if hasattr(each, "__dict__")]
    held = [vars(each).get(_ORDER) for each in cameras]
    for each in cameras:
        vars(each)[_ORDER] = keys
    try:
        yield
    finally:
        for each, before in zip(cameras, held, strict=True):
            if before is None:
                vars(each).pop(_ORDER, None)
            else:
                vars(each)[_ORDER] = before


#: The camera attribute under which :func:`canonical_order` holds the grid
#: its depth keys are snapped to.
_ORDER = "_xf_canonical_order"


def _position(value: Any, grid: float) -> Any:
    return snap(value, grid)


def _ratio(value: Any, grid: float) -> Any:
    return snap(value, RATIO_GRID)


def _scale(value: Any, grid: float) -> Any:
    return relative(value)


def _affine(value: Any, grid: float) -> np.ndarray:
    """An affine (``(3, 4)``, or ``(n, 3, 4)``): its linear part a ratio, its
    translation a position.
    """
    found = np.array(value, dtype=np.float64)
    found[..., :3] = snap(found[..., :3], RATIO_GRID)
    found[..., 3] = snap(found[..., 3], grid)
    return found


def _as_given(value: Any, grid: float) -> Any:
    return value


#: What each view field is.
_VIEW: dict[str, Callable[[Any, float], Any]] = {
    "frame_width": _scale,
    "frame_height": _scale,
    "frame_center": _position,
    "mapping_centre": _position,
    "focal_distance": _position,
    "light_source": _position,
    "phi": _ratio,
    "theta": _ratio,
    "gamma": _ratio,
    "zoom": _scale,
    "pixel_width": _as_given,
    "pixel_height": _as_given,
    "camera": _as_given,
    "background": _as_given,
    "cairo_line_width_multiple": _as_given,
    "use_z_index": _as_given,
    "exponential_projection": _as_given,
    "shading_factor": _as_given,
    "should_apply_shading": _as_given,
    "light_model": _as_given,
}

#: What each record field is, but those that refer to shapes
#: (:meth:`Canonical._record`).
_RECORD: dict[str, Callable[[Any, float], Any]] = {
    "sort_point": _position,
    "fixed_orientation_centre": _position,
    "gradient": _position,
    "corners": _position,
    "place": _affine,
    "placements": _affine,
    "mix": _as_given,
    "features": _as_given,
    "layer": _as_given,
    "opacity": _as_given,
    "space": _as_given,
    "z_index": _as_given,
    "shade_in_3d": _as_given,
    "joint": _as_given,
    "cap": _as_given,
    "fill": _as_given,
    "stroke": _as_given,
    "background_stroke": _as_given,
    "stroke_width": _as_given,
    "background_stroke_width": _as_given,
    "paint_b": _as_given,
    "dash": _as_given,
    "fill_image": _as_given,
    "uv": _as_given,
    "grid": _as_given,
    "face_fill": _as_given,
    "face_stroke": _as_given,
    "face_ends": _as_given,
    "face_widths": _as_given,
    "colors": _as_given,
    "radius": _as_given,
    # An instances record's own: its members' colour tables and objects; its
    # placements are an affine's (above) and its parts' fields are snapped
    # as a record's (:meth:`Canonical._part`).
    "instance_fill": _as_given,
    "instance_stroke": _as_given,
    "instance_widths": _as_given,
    "objects": _as_given,
    "resampling": _as_given,
    "image_opacity": _as_given,
    # What the record was drawn from: no geometry; only a camera-facing label's
    # placement reads it.
    "source": _as_given,
    "facing_group": _as_given,
}


_placer: dict[str, Any] = {}


def _placing_camera(view: Mapping[str, Any]) -> Any:
    """CE's 3D camera set from ``view`` as the Cairo drawer sets it."""
    if "drawer" not in _placer:
        from .cairo_painter import CairoDrawer

        _placer["drawer"] = CairoDrawer()
    return _placer["drawer"]._camera(view, "joins")


def _placed(view: Mapping[str, Any], points: np.ndarray) -> np.ndarray:
    """A world-space path's points as CE's 3D camera places them for Cairo
    (``ThreeDCamera.project_points``), the camera set from ``view`` as the
    Cairo drawer sets it.
    """
    return _placing_camera(view).project_points(points)


def shades(view: Mapping[str, Any] | None) -> bool:
    """Whether ``view``'s camera shades what it draws in 3D."""
    return (
        view is not None
        and view.get("camera") == "three_d"
        and bool(view.get("should_apply_shading", True))
    )


def _classified(
    table: Mapping[str, Callable[[Any, float], Any]], what: str, name: str
) -> Callable[[Any, float], Any]:
    found = table.get(name)
    if found is None:
        raise ValueError(f"canonical: a {what} field {name!r} is not classified")
    return found


class Canonical:
    """Deltas as the core receives them, their geometry snapped to the
    frame's input grid, each path's flatness decided before the snap.

    A path shape is uploaded snapped, keyed by its snapped points. A path
    record that the core would make points of (a reveal window cut from its
    shape, a blend with a second shape) is made into those points here, with
    the engine's own functions (:mod:`.geometry`, which give the scene's
    points bit for bit) on the shapes as the scene made them, and snapped:
    the core draws the same snapped points from a record as from the points
    a live capture hands it, where snapping the shapes and the parameter
    apart would not. Its paint blend (``paint_b``, ``mix``) stays the core's.

    Shapes whose points snap alike are one snapped shape, uploaded while the
    first of its holders (a shape of the stream, a record made into points,
    or a canonical prototype, held as it is) holds it and released with the
    last, as each delta ends: a shape held when a delta starts and when it ends is neither uploaded nor
    released by it, whatever held it in between. The stream's uploads are
    counted first, then its releases, then its records, as the core applies
    them.

    With ``planes`` (the core's input), a stream of the deltas as made, held
    by the core (``arachne_core.Stream``), decides how each path a record
    draws lies, and the snapped record carries it.

    ``light`` is the light model a 3D view is drawn in, ``(code, parameters)``
    as the view's ``light_model`` takes it; ``None`` states none, which the
    core reads as CE's.

    ``measure``: whether the snap measures point equality (:func:`_measure`);
    :data:`MEASURE` unless given. Measured or not, the deltas it hands on are
    the same.
    """

    def __init__(
        self,
        *,
        planes: bool = True,
        light: tuple[int, tuple[float, ...]] | None = None,
        measure: bool | None = None,
    ) -> None:
        #: The light model a 3D view is stated in, or ``None``.
        self.light = light
        self._measuring = MEASURE if measure is None else bool(measure)
        #: Each path shape of the stream held, by its own key, as the scene
        #: made it.
        self._shapes: dict[bytes, Shape] = {}
        #: Each stream shape held, by its own key: the ways of drawing it its
        #: point equality was measured for at the grid held (as
        #: :meth:`_hold`'s ``uses``).
        self._measured: dict[bytes, set[Way]] = {}
        #: Each holder's snapped shape key: a stream shape's key,
        #: ``("slot", slot)`` for a record made into points, or
        #: ``("prototype", key)`` for a canonical prototype, held as it is.
        self._snapped: dict[Any, bytes] = {}
        #: Each snapped shape held, by its key: its holders.
        self._holders: dict[bytes, set[Any]] = {}
        #: Within a delta: the snapped shapes it made, and the keys whose
        #: holders it changed, in the order it did (:meth:`_settle_shapes`).
        self._made: dict[bytes, Shape] = {}
        self._touched: dict[bytes, None] = {}
        #: Each record held, by slot, as the scene made it.
        self._records: dict[int, Record] = {}
        #: The view held, as the scene made it.
        self._view: dict[str, Any] | None = None
        #: The grid the held geometry is snapped to.
        self.grid: float | None = None
        #: The frame's grid, where the drawing decided it over every view the
        #: frame is drawn through (:func:`input_grid`, once per frame: a live
        #: frame's cameras each describe through a Canonical of their own);
        #: ``None``, decided here from the views this stream holds.
        self.frame_grid: float | None = None
        #: Each held record's planarity codes, by slot.
        self._planes: dict[int, tuple[int, ...]] = {}
        #: Each held record's joins as last handed to the core, by slot: they
        #: follow the view (:meth:`_joins`), so a view that moves them sets the
        #: record again.
        self._joins_sent: dict[int, tuple[int, ...] | None] = {}
        #: How each held record's joins are decided through a view of the
        #: camera kind held beside it, by slot (:meth:`_join_way`).
        self._join_ways: dict[int, tuple[Record, Any, Any]] = {}
        self._decider: Any = None
        if planes:
            import arachne_core

            self._decider = arachne_core.Stream()

    def __call__(self, delta: Delta) -> Delta:
        found = Delta(t=delta.t, seq=delta.seq, objects=list(delta.objects))
        held = set(self._holders)
        self._made = {}
        self._touched = {}
        shading = shades(self._view)
        delta = self._lit(delta)
        if delta.view is not None:
            self._view = dict(delta.view)
        reshade = shades(self._view) != shading
        for slot, record in delta.set:
            self._records[slot] = record
        for slot in delta.remove:
            self._records.pop(slot, None)
            self._planes.pop(slot, None)
            self._joins_sent.pop(slot, None)
            self._join_ways.pop(slot, None)
        for slot, source, group in delta.source:
            # What is held of a record carries its new source, so that the
            # record set again does.
            self._records[slot] = self._records[slot].with_source(source, group)
        self._decide(delta)
        grid = self.frame_grid
        if grid is None:
            grid = input_grid(self._views())
        regrid = grid != self.grid
        self.grid = grid
        if self._view is not None and (delta.view is not None or regrid):
            found.view = self._view_of(self._view)
        # How each held record draws a stream shape's points: a face group as
        # its faces, each its own run; anything else as the points whole.
        uses: dict[bytes, set[Way]] = {}
        for record in self._records.values() if self._measuring else ():
            key = record.fields.get("shape")
            if isinstance(key, bytes):
                uses.setdefault(key, set()).add(_way(record))
        uploaded: set[bytes] = set()
        for shape in delta.upload:
            if shape.kind == "image":
                found.upload.append(shape)
            elif shape.emitted:
                # A canonical prototype on its own grid already (:mod:`.affine`):
                # held as it is, beside the snapped shapes, whose key it may be.
                self._pass(shape)
            elif shape.kind == "path":
                # The stream's own shape of a prototype's key takes the key:
                # held snapped from here on.
                self._let_go(("prototype", shape.key), found)
                self._shapes[shape.key] = shape
                if self._measuring:
                    self._measured[shape.key] = set(uses.get(shape.key, {1}))
                self._hold(shape.key, shape.data, found, self._measured.get(shape.key))
                uploaded.add(shape.key)
            else:
                raise ValueError(f"canonical: a {shape.kind} shape is not classified")
        if regrid:
            for key, shape in self._shapes.items():
                if self._measuring:
                    self._measured[key] = set(uses.get(key, {1}))
                self._hold(key, shape.data, found, self._measured.get(key))
        elif self._measuring:
            # A shape held from an earlier delta that a record begins to draw
            # another way: measured that way now.
            for key, wanted in uses.items():
                if key in uploaded or key not in self._shapes:
                    continue
                new = wanted - self._measured.setdefault(key, set())
                if new:
                    points = self._shapes[key].data
                    _measure(points, _position(points, grid), new)
                    self._measured[key] |= new
        found.upload_paints = list(delta.upload_paints)
        for key in delta.release:
            self._measured.pop(key, None)
            if self._shapes.pop(key, None) is not None:
                self._let_go(key, found)
            elif ("prototype", key) in self._snapped:
                self._let_go(("prototype", key), found)
            else:
                found.release.append(key)
        setting = dict(delta.set)
        if regrid:
            setting.update(
                (slot, record)
                for slot, record in sorted(self._records.items())
                if slot not in setting
            )
        elif reshade:
            # The camera starts or stops shading: each shaded path held is
            # set again, with the normals it is lit by now, or none.
            setting.update(
                (slot, record)
                for slot, record in sorted(self._records.items())
                if slot not in setting
                and record.kind in _PATH_KINDS
                and record.fields.get("shade_in_3d")
            )
        decided: dict[int, tuple[int, ...] | None] = {}
        if delta.view is not None and not regrid:
            # A path's joins are decided through the view: each held path
            # whose joins the new view moves is set again with them.
            held_paths = [
                (slot, record)
                for slot, record in sorted(self._records.items())
                if slot not in setting and record.kind == "path"
            ]
            decided = self._joins_of(held_paths)
            setting.update(
                (slot, record)
                for slot, record in held_paths
                if decided[slot] != self._joins_sent.get(slot)
            )
        decided.update(
            self._joins_of(
                [
                    (slot, record)
                    for slot, record in setting.items()
                    if slot not in decided
                ]
            )
        )
        normals = self._normals(setting, grid)
        corners = self._corner_normals(setting)
        found.set = [
            (
                slot,
                self._record(
                    slot,
                    record,
                    found,
                    decided[slot],
                    normals.get(slot),
                    corners.get(slot),
                ),
            )
            for slot, record in setting.items()
        ]
        for slot in delta.remove:
            self._let_go(("slot", slot), found)
        self._settle_shapes(held, found)
        found.remove = list(delta.remove)
        found.order = None if delta.order is None else list(delta.order)
        # A record set again here carries its new source itself.
        found.source = [row for row in delta.source if row[0] not in setting]
        return found

    def _views(self) -> list[Mapping[str, Any]]:
        """Each view that sees the held geometry: the frame's, and each
        display's sub-frame view.
        """
        views: list[Mapping[str, Any]] = [] if self._view is None else [self._view]
        for record in self._records.values():
            sub_frame = record.fields.get("sub_frame")
            if sub_frame is not None:
                views.append(sub_frame[1])
        return views

    def _decide(self, delta: Delta) -> None:
        """How each path of the records ``delta`` sets lies, decided by the
        core on the values as made.
        """
        if self._decider is None:
            return
        self._decider.apply(delta.to_core())
        slots = [slot for slot, record in delta.set if record.kind in _PATH_KINDS]
        for slot in slots:
            self._planes.pop(slot, None)
        if slots and self._view is not None:
            for slot, codes in self._decider.planes(slots).items():
                self._planes[slot] = tuple(codes)

    def _normals(
        self, setting: Mapping[int, Record], grid: float
    ) -> dict[int, list[tuple[float, ...]]]:
        """The normals each shaded record of ``setting`` is lit by, decided
        by the core on the values as made for points snapped to ``grid``,
        snapped to :data:`RATIO_GRID`; by slot.
        """
        slots = [slot for slot, record in setting.items() if record.kind in _PATH_KINDS]
        if self._decider is None or not slots or self._view is None:
            return {}
        return {
            slot: [snap(tuple(n), RATIO_GRID) for n in normals]
            for slot, normals in self._decider.normals(slots, grid).items()
        }

    def _lit(self, delta: Delta) -> Delta:
        """``delta`` with its 3D view stated in :attr:`light`, where it has
        one and a light is stated.
        """
        view = delta.view
        if self.light is None or view is None or view.get("camera") != "three_d":
            return delta
        return dataclasses.replace(delta, view={**view, "light_model": self.light})

    def _corner_normals(
        self, setting: Mapping[int, Record]
    ) -> dict[int, tuple[tuple[float, ...], ...]]:
        """The corner normals each shaded face group of ``setting`` is lit by
        under the soft light, decided by the core on the values as made,
        snapped to :data:`RATIO_GRID`; by slot. None under CE's light.
        """
        slots = [
            slot for slot, record in setting.items() if record.kind == "face_group"
        ]
        if (
            self._decider is None
            or not slots
            or self._view is None
            or self.light is None
        ):
            return {}
        found = {}
        for slot, normals in self._decider.corner_normals(slots).items():
            snapped = snap(np.asarray(normals, dtype=np.float64), RATIO_GRID)
            found[slot] = tuple(map(tuple, snapped.tolist()))
        return found

    def _hold(
        self,
        holder: Any,
        points: Any,
        found: Delta,
        uses: Set[Way] | None = frozenset({1}),
    ) -> bytes:
        """``points`` snapped, held by ``holder`` (instead of what it held);
        their key. Whether the delta uploads them is decided once it is built
        (:meth:`_settle_shapes`). ``uses``: each way the points are drawn
        (:data:`Way`: a face group's faces; 1, whole), measured if the snap
        measures.
        """
        assert self.grid is not None
        shape = Shape("path", _position(points, self.grid))
        if self._measuring:
            _measure(points, shape.data, uses or frozenset({1}))
            point_equality_counts["measured"] += 1
        else:
            point_equality_counts["unmeasured"] += 1
        if self._snapped.get(holder) == shape.key:
            return shape.key
        holders = self._holders.setdefault(shape.key, set())
        if not holders:
            self._made.setdefault(shape.key, shape)
            self._touched[shape.key] = None
        holders.add(holder)
        self._let_go(holder, found)
        self._snapped[holder] = shape.key
        return shape.key

    def _pass(self, shape: Shape) -> None:
        """``shape``, a canonical prototype, held as it is under its own key,
        by ``("prototype", key)``: with the snapped shapes, so that the delta
        uploads and releases each key once, however its holders snapped to it
        (:meth:`_settle_shapes`).
        """
        holder = ("prototype", shape.key)
        if holder in self._snapped:
            return
        holders = self._holders.setdefault(shape.key, set())
        if not holders:
            self._made.setdefault(shape.key, shape)
            self._touched[shape.key] = None
        holders.add(holder)
        self._snapped[holder] = shape.key

    def _let_go(self, holder: Any, found: Delta) -> None:
        """``holder`` holds its snapped shape no longer. Whether the delta
        releases it is decided once it is built (:meth:`_settle_shapes`).
        """
        key = self._snapped.pop(holder, None)
        if key is None:
            return
        holders = self._holders[key]
        holders.discard(holder)
        if not holders:
            del self._holders[key]
            self._touched[key] = None

    def _settle_shapes(self, held: set[bytes], found: Delta) -> None:
        """The snapped shapes ``found`` uploads and releases, from what was
        ``held`` before it and what is held once it is built: a shape held at
        both ends is neither, however its holders changed in between (two
        records that swap shapes), and one nothing holds at the end is
        released in this delta.
        """
        for key in self._touched:
            if key in self._holders and key not in held:
                found.upload.append(self._made[key])
            elif key not in self._holders and key in held:
                found.release.append(key)

    def _key(self, key: bytes) -> bytes:
        """A shape's key as the core holds it: its snapped shape's, for a
        path shape of the stream.
        """
        return self._snapped.get(key, key)

    def _view_of(self, view: Mapping[str, Any]) -> dict[str, Any]:
        assert self.grid is not None
        found = {
            name: _classified(_VIEW, "view", name)(value, self.grid)
            for name, value in view.items()
        }
        found["input_grid"] = self.grid
        return found

    def _points(self, fields: dict[str, Any]) -> np.ndarray | None:
        """The points the core would make of a path record's shape (popping
        its ``reveal`` and ``blend``), or ``None`` where it makes none.
        """
        from .geometry import blended, revealed

        reveal = fields.pop("reveal", None)
        blend = fields.pop("blend", None)
        if reveal is None and blend is None:
            return None
        if fields.get("place") is not None and not np.array_equal(
            fields["place"], _IDENTITY
        ):
            raise ValueError("canonical: a placed path with a reveal or blend")
        points = self._shapes[fields["shape"]].data
        if reveal is not None:
            points = revealed(points, *reveal)
        if blend is not None:
            key, place, t = blend
            if not np.array_equal(place, _IDENTITY):
                raise ValueError("canonical: a blend with a placed second shape")
            points = blended(points, self._shapes[key].data, t)
        return points

    def _record(
        self,
        slot: int,
        record: Record,
        found: Delta,
        joins: tuple[int, ...] | None,
        normals: list[tuple[float, ...]] | None = None,
        corner_normals: tuple[tuple[float, ...], ...] | None = None,
    ) -> Record:
        """``record`` as the core receives it, carrying ``joins``, its joins
        as decided through the view held (:meth:`_joins_of`).
        """
        assert self.grid is not None
        grid = self.grid
        fields = dict(record.fields)
        points = self._points(fields) if record.kind == "path" else None
        if points is not None:
            fields["shape"] = self._hold(("slot", slot), points, found)
        else:
            self._let_go(("slot", slot), found)
        snapped: dict[str, Any] = {}
        for name, value in fields.items():
            if value is None:
                snapped[name] = None
            elif name == "shape":
                snapped[name] = value if points is not None else self._key(value)
            elif name == "clip":
                key, place = value
                snapped[name] = (self._key(key), _affine(place, grid))
            elif name in ("blend", "reveal"):
                raise ValueError(f"canonical: a {record.kind} record with a {name}")
            elif name == "pre_projected":
                snapped[name] = {
                    **value,
                    "points": self._key(value["points"]),
                    "gradient": (
                        None
                        if value.get("gradient") is None
                        else _position(value["gradient"], grid)
                    ),
                }
            elif name == "sub_frame":
                rank, view, order = value
                snapped[name] = (rank, self._view_of(view), list(order))
            elif name == "parts":
                snapped[name] = tuple(self._part(part, grid) for part in value)
            else:
                snapped[name] = _classified(_RECORD, "record", name)(value, grid)
        if slot in self._planes:
            snapped["planes"] = self._planes[slot]
        if normals is not None:
            snapped["normals"] = normals
        if corner_normals is not None:
            snapped["corner_normals"] = corner_normals
        self._joins_sent[slot] = joins
        if joins is not None:
            snapped["joins"] = joins
        return Record(record.kind, snapped)

    def _part(self, part: Mapping[str, Any], grid: float) -> dict[str, Any]:
        """An instances record's part (XF 1.7) as the core receives it: its
        shape's key the snapped shape's, its other fields snapped as a
        record's.
        """
        return {
            name: (
                self._key(value)
                if name == "shape"
                else _classified(_RECORD, "part", name)(value, grid)
            )
            for name, value in part.items()
        }

    def _joins_of(
        self, records: Sequence[tuple[int, Record]]
    ) -> dict[int, tuple[int, ...] | None]:
        """Each of ``records``' joins through the view held, by slot, as
        :meth:`_joins` decides them: the paths of one cubic together
        (:func:`joinless`), those whose ends may meet and the rest each alone.
        """
        view = self._view
        found: dict[int, tuple[int, ...] | None] = {}
        together: list[tuple[int, Record]] = []
        ends: list[np.ndarray] = []
        for slot, record in records:
            way = None if view is None else self._join_way(slot, record, view)
            if way is None:
                found[slot] = None
            elif way is _ALONE:
                found[slot] = self._joins(record)
            else:
                together.append((slot, record))
                ends.append(way)
        if together:
            assert view is not None
            apart = joinless(np.stack(ends), view)
            for (slot, record), none in zip(together, apart, strict=True):
                found[slot] = None if none else self._joins(record)
        return found

    def _join_way(self, slot: int, record: Record, view: Mapping[str, Any]) -> Any:
        """How ``record``'s joins are decided through ``view`` (:meth:`_joins`):
        ``None`` where none are, by its kind or its fields (:func:`projects_joins`,
        which reads of the view only its camera's kind); the first and last
        of its points where it is a path of one cubic drawing its shape's
        points, to be decided together (:func:`joinless`); :data:`_ALONE`
        elsewhere. Held by slot for the record and the camera's kind.
        """
        kind = view.get("camera")
        held = self._join_ways.get(slot)
        if held is not None and held[0] is record and held[1] == kind:
            return held[2]
        fields = record.fields
        way: Any = _ALONE
        if record.kind != "path":
            way = None
        elif (
            fields.get("reveal") is not None
            or fields.get("blend") is not None
            or fields.get("pre_projected") is not None
        ):
            # Points made here, or placed before: decided alone.
            way = _ALONE
        elif not projects_joins(fields, view):
            way = None
        else:
            key = fields.get("shape")
            shape = self._shapes.get(key) if isinstance(key, bytes) else None
            if shape is not None and len(shape.data) == 4:
                way = np.asarray(shape.data, dtype=np.float64)[[0, 3]]
        self._join_ways[slot] = (record, kind, way)
        return way

    def _joins(self, record: Record) -> tuple[int, ...] | None:
        """A stroked path's miter joins as Cairo decides them on its points as
        made (:func:`path_joins`); ``None`` elsewhere.
        """
        fields = dict(record.fields)
        view = self._view
        if record.kind != "path" or view is None:
            return None
        # The points drawn: a reveal's or a blend's, made from its shapes as
        # the core makes them.
        made = self._points(fields)
        pre = fields.get("pre_projected")
        if made is not None:
            points = made
        else:
            key = pre["points"] if pre is not None else fields.get("shape")
            shape = None if key is None else self._shapes.get(key)
            if shape is None:
                return None
            points = shape.data
        return path_joins(fields, points, view)


def projects_joins(fields: Mapping[str, Any], view: Mapping[str, Any]) -> bool:
    """Whether :func:`path_joins` decides the joins of a path record of
    ``fields`` through ``view``, on its points as Cairo is handed them
    (placed by a 3D camera first, :func:`places_joins`): one stroked, with
    miter joins, neither placed nor kept facing the camera, and of world
    space where a 3D camera places its points. Of the view it reads only
    whether its camera is a 3D one.
    """
    if fields.get("joint", "auto") not in ("auto", "miter"):
        return False
    # Stroked at either end of a paint blend.
    if not any(
        block.get(paint) is not None and block.get(width)
        for block in (fields, fields.get("paint_b") or {})
        for paint, width in (
            ("stroke", "stroke_width"),
            ("background_stroke", "background_stroke_width"),
        )
    ):
        return False
    # A placed path, or one the camera keeps facing it, is placed by the
    # drawer otherwise than here: not decided.
    place = fields.get("place")
    if fields.get("fixed_orientation_centre") is not None or (
        place is not None and not np.array_equal(place, _IDENTITY)
    ):
        return False
    # The camera places a world-space path's points before Cairo strokes
    # them; a path in any other space is not decided here.
    return not (
        fields.get("pre_projected") is None
        and view.get("camera") == "three_d"
        and fields.get("space", "world") != "world"
    )


def places_joins(fields: Mapping[str, Any], view: Mapping[str, Any]) -> bool:
    """Whether :func:`path_joins` places a path record of ``fields`` through
    ``view``'s 3D camera to decide its joins: one it decides
    (:func:`projects_joins`), not placed before, on a 3D camera.
    """
    return (
        projects_joins(fields, view)
        and fields.get("pre_projected") is None
        and view.get("camera") == "three_d"
    )


#: A path's joins decided alone (:meth:`Canonical._join_way`).
_ALONE: Any = object()

#: How many of Cairo's fixed-point units (1/256 px) apart :func:`joinless`
#: must find a path's two ends, beyond :data:`_SLACK` of the magnitudes it
#: computed them from, to decide it has no joins: twice the one unit past
#: which their rounded points differ.
_APART = 2.0
#: The part of the magnitudes a value is computed from that :func:`joinless`
#: allows the same arithmetic over another array to move it by: a million
#: times what the few operations it takes can.
_SLACK = 1e-6
#: The projection scales (factor times zoom) :func:`joinless` clears: CE
#: rounds the scale before it scales a point, so a scale near the least
#: floats moves by a whole part of itself with its depth's last bit, and one
#: near the largest overflows what it scales.
_SCALES = (2.0**-500, 2.0**500)
#: What a value of the least magnitudes may move by however it is rounded:
#: a few of the least normal floats.
_TINY = 2.0**-1000


def joinless(ends: np.ndarray, view: Mapping[str, Any]) -> np.ndarray:
    """Of paths of one cubic each whose joins :func:`path_joins` decides
    (:func:`projects_joins`), on their own points or placed by the 3D camera
    (``pre_projected`` none), given by their first and last points as made
    (``ends``, ``(n, 2, 3)``): whether it surely decides each none through
    ``view``, found for all of them in one array operation.

    Cairo joins a path of one cubic only where it closes it, which needs its
    last point, rounded to its fixed point, to be its first
    (:func:`.joins.joins`). Placed and mapped here all at once, a path's
    ends come out within a few units in the last place of the magnitudes
    they are computed from of where :func:`path_joins` places them alone,
    the same arithmetic over another array. Where they lie more than
    :data:`_APART` units apart beyond :data:`_SLACK` of those magnitudes,
    their rounded points differ, and it decides none. ``False`` wherever
    that is not sure: ends within a few units of each other, a point near
    the camera's plane or past it, or one not finite. Ask
    :func:`path_joins` of those.
    """
    ends = np.asarray(ends, dtype=np.float64).reshape(-1, 2, 3)
    n = len(ends)
    if not n:
        return np.zeros(0, dtype=bool)
    points = ends.reshape(-1, 3)
    xx, yy, x0, y0 = cairo_matrix(view)
    with np.errstate(all="ignore"):
        if view.get("camera") == "three_d":
            camera = _placing_camera(view)
            placed = camera.project_points(points)
            # The magnitudes placing a point adds: its offset from the
            # frame's centre (a rotation's entries are at most 1), scaled as
            # the projection scales it. A point within a thousandth of the
            # camera's plane, or past it, is not sure: there the projection
            # turns on the last bits of its depth.
            offset = points - np.asarray(camera.frame_center, dtype=np.float64)
            size = np.abs(offset).sum(axis=1)
            focal = float(camera.get_focal_distance())
            rotated = offset @ np.asarray(camera.get_rotation_matrix()).T
            depth = focal - rotated[:, 2]
            # The projection's factor is at most focal / depth, exponential
            # or not; its scale is not cleared outside a normal range.
            scale = np.abs(focal / depth) * abs(float(camera.get_zoom()))
            steady = (
                (depth > 1e-3 * (abs(focal) + size))
                & (focal > 0)
                & (scale >= _SCALES[0])
                & (scale <= _SCALES[1])
            )
            reach = size * scale
        else:
            placed = points
            steady = np.ones(len(points), dtype=bool)
            reach = np.abs(points[:, :2]).sum(axis=1)
        x = (xx * placed[:, 0] + x0) * 256.0
        y = (yy * placed[:, 1] + y0) * 256.0
        slack = _SLACK * (
            256.0 * max(abs(xx), abs(yy)) * (reach + _TINY) + np.abs(x) + np.abs(y)
        )
        x, y, slack = x.reshape(n, 2), y.reshape(n, 2), slack.reshape(n, 2)
        margin = _APART + slack.sum(axis=1)
        apart = (np.abs(x[:, 0] - x[:, 1]) > margin) | (
            np.abs(y[:, 0] - y[:, 1]) > margin
        )
        sure = (
            steady.reshape(n, 2).all(axis=1)
            & np.isfinite(x).all(axis=1)
            & np.isfinite(y).all(axis=1)
            & np.isfinite(margin)
        )
    return apart & sure


def path_joins(
    fields: Mapping[str, Any], points: np.ndarray, view: Mapping[str, Any]
) -> tuple[int, ...] | None:
    """The miter joins of a path record of ``fields`` drawing ``points`` (its
    shape's, or what a reveal or a blend made of it), as Cairo decides them
    through ``view`` (:func:`.joins.joins`), where a drawer handed them
    snapped could decide otherwise; ``None`` elsewhere, and where it projects
    nothing to decide (:func:`projects_joins`).
    """
    if not projects_joins(fields, view):
        return None
    if fields.get("pre_projected") is None and view.get("camera") == "three_d":
        points = _placed(view, points)
    return cairo_joins(points, view)


#: CE's ``tolerance_for_point_equality`` and the relative tolerance of its
#: ``consider_points_equals_2d``.
_POINT_EQUALITY = 1e-6
_POINT_RTOL = 1e-5

#: Every path whose snapped points CE's point-equality rule decides otherwise
#: than its points as made, where its cubics join or its subpaths close: the
#: number of points, the coordinates compared (2 as the core compares them on
#: a flat camera, 3 for the placed points of a 3D one), and how many
#: boundaries differ. Measured, never acted on; the tests assert it stays
#: empty.
point_equality_disagreements: list[tuple[int, int, int]] = []

#: Whether a snap measures point equality unless told (:class:`Canonical`'s
#: ``measure``). Only the tests read what it finds, so production does not;
#: the test session turns it on.
MEASURE: bool = False

#: The path shapes snapped, measured and not, counted from the module's
#: import and never reset: the tests' guard that every shape a test snaps was
#: measured reads how they grow.
point_equality_counts: dict[str, int] = {"measured": 0, "unmeasured": 0}


def _equal(a: np.ndarray, b: np.ndarray, dims: int) -> np.ndarray:
    gap = np.abs(a[..., :dims] - b[..., :dims])
    within = gap <= _POINT_EQUALITY + _POINT_RTOL * np.abs(b[..., :dims])
    return np.all((gap == 0) | within, axis=-1)


def _boundaries(points: np.ndarray, splits: np.ndarray, dims: int) -> np.ndarray:
    """CE's decisions on ``points``: whether each cubic's end is the next's
    start, then, for each subpath ``splits`` (the starts of those that do
    not join) delimit, whether its end is its start.
    """
    at = np.arange(4, len(points), 4)
    joins = _equal(points[at - 1], points[at], dims)
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(points)]])
    long = ends - starts >= 4
    closes = _equal(points[starts[long]], points[ends[long] - 1], dims)
    return np.concatenate([joins, closes])


def _measure(points: Any, snapped: np.ndarray, uses: Set[Way]) -> None:
    """Records in :data:`point_equality_disagreements` where ``snapped``,
    ``points`` snapped, is decided otherwise for each of ``uses``: the
    points drawn as that many paths in equal runs, or as paths split at
    those indices (:data:`Way`: a face group's faces; 1, whole).
    """
    made = np.asarray(points, dtype=np.float64)
    for way in sorted(uses, key=repr):
        cuts = list(way) if isinstance(way, tuple) else way
        for run, snapped_run in zip(
            np.split(made, cuts), np.split(snapped, cuts), strict=True
        ):
            _count_disagreements(run, snapped_run)


def _count_disagreements(made: np.ndarray, snapped: np.ndarray) -> None:
    """Records ``made`` in :data:`point_equality_disagreements` where its
    snapped points' boundaries are decided otherwise.
    """
    if made.ndim != 2 or len(made) < 4:
        return
    for dims in (2, 3):
        at = np.arange(4, len(made), 4)
        splits = at[~_equal(made[at - 1], made[at], dims)]
        differ = int(
            (
                _boundaries(made, splits, dims) != _boundaries(snapped, splits, dims)
            ).sum()
        )
        if differ:
            point_equality_disagreements.append((len(made), dims, differ))


#: The identity placement.
_IDENTITY = np.hstack([np.eye(3), np.zeros((3, 1))])
