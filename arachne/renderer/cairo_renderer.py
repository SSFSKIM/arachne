from __future__ import annotations

import functools
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from arachne.utils.hashing import get_hash_from_play_call

from .. import config, logger, routing
from .._config.video_encoder import video_encoder_fingerprint, with_thread_share
from ..camera.camera import Camera, _on_picture_read
from ..compose.guard import check_render
from ..mobject.mobject import Mobject, _AnimationBuilder
from ..scene.scene_file_writer import SceneFileWriter, is_uncached, uncached_key
from ..timeline.camera_code import as_the_engine_made, drawn_cameras
from ..timeline.clock import TICK_RATE, exact, frames_in
from ..timeline.draw import Drawing, DrawReuse, LiveFrames
from ..timeline.execution import UNREPEATABLE, Reexecute
from ..utils.exceptions import EndSceneEarlyException
from ..utils.iterables import list_update
from . import workers
from .protocol import RendererCapabilities

if TYPE_CHECKING:
    from arachne._config.render_session import RenderSessionSpec
    from arachne.animation.animation import Animation
    from arachne.compose.session import Route
    from arachne.scene.scene import Scene
    from arachne.scene.scene_file_writer import _SceneFileWriterSettings
    from arachne.timeline.record import PlayRecord

    from ..typing import PixelArray

__all__ = ["CairoRenderer"]


@dataclass(frozen=True)
class _DrawConfig:
    """The configuration a play's frames are drawn under, as it is when the
    play runs: a play drawn later, in this process or by a worker, is drawn
    under the configuration it ran under. Every other configuration a draw
    reads is guarded by the record (the pixel shape).
    """

    static_layer: bool
    draw_path: str
    draw_reuse: bool

    @classmethod
    def now(cls) -> _DrawConfig:
        return cls(config.static_layer, config.draw_path, config.draw_reuse)


@dataclass(frozen=True)
class _Deferred:
    """A play of a render whose frames wait for the scene's record to be
    complete: ``number``, its index in the render; ``play``, its record;
    ``frames``, its instants of the frame grid; ``key``, its partial-movie
    key as registered, ``None`` when it has no segment (skipped, or showing
    in no frame); ``drawing``, the configuration it ran under. Whether its
    frames are drawn, or taken from the cache, is decided when it is drawn
    (:meth:`CairoRenderer._looked_up`), and a frozen frame whose frames are
    not drawn has its static picture drawn instead
    (:meth:`CairoRenderer._draw_still`).
    """

    number: int
    play: PlayRecord
    frames: list[Fraction]
    key: str | None
    drawing: _DrawConfig


def _stop_progress_monitor() -> None:
    """Stop the progress bars' monitor thread while no bar is open: tqdm
    starts it with the first bar of the process and keeps it to the end,
    and starts it again with the next bar.
    """
    from tqdm import tqdm

    with tqdm.get_lock():
        monitor = tqdm.monitor
        if monitor is None or tqdm._instances:
            return
        tqdm.monitor = None
    # Outside the lock, which the monitor takes as it wakes.
    monitor.exit()


class CairoRenderer:
    """A renderer using Cairo.

    Attributes
    ----------
    num_plays : int
        Number of play() functions in the scene.

    time : float
        Time elapsed since initialisation of scene.

    draws : DrawReuse
        The frame drawn last from the record, which the next frame drawn
        from the same recorded state reuses (``draw_reuse``): kept for one
        execution of the scene.

    frame_runs : dict[int, tuple[int, ...]]
        Per play drawn from the record (by index), its frames as runs of
        equal frames, in order: a frozen frame's are one run, and a frame
        that reused the frame before it extends that frame's run. Every
        frame is written all the same.

    drawn_by : tuple[workers.WorkerReport, ...]
        With ``render_workers`` above 1, the worker processes that drew and
        encoded the render's frames, each a contiguous range of its plays,
        in order (:mod:`.workers`); none when the render's own process drew
        them.

    worker_fallback : str | None
        Why a render that asked for workers drew its frames in its own
        process, as one would: a scene with a play drawn as it runs, cached
        or sectioned output, a GIF, no video, one play to draw, a camera
        whose drawing runs code no record holds, or a thread alive beside
        the render's. ``None`` when it asked for none, or they drew it.

    frames_drawn : str | None
        How a render that asked for workers, or drew on the ``gpu`` route,
        drew its frames, as logged once every one is drawn and written (a
        render that raises logs none):
        ``frames drawn: route=<cpu|gpu> workers=<used> asked=<asked>``, with
        `` fallback="<reason>"`` when it asked for workers and none drew
        (``workers=0``): its :attr:`worker_fallback`, or that nothing was
        left for them to draw.

    A render waits for its scene's record to be complete: each play is
    recorded as the script calls it, keyed and given its segment and its
    section then, and only once the script has ended is the scene's route
    chosen from the record (:mod:`arachne.routing`), each play looked up in
    the cache under its key qualified by that route, in call order, and
    drawn. An execution that must draw sooner (:meth:`_draw_here`) is live
    from then on, for the rest of the render: it draws each play as it runs,
    on Cairo, and a GPU-only capability is refused in it
    (:mod:`arachne.compose.guard`).
    """

    capabilities = RendererCapabilities(live_preview=False)

    def __init__(
        self,
        file_writer_class: type[SceneFileWriter] = SceneFileWriter,
        camera_class: type[Camera] | None = None,
        skip_animations: bool = False,
        **kwargs: Any,
    ):
        # All of the following are set to EITHER the value passed via kwargs,
        # OR the value stored in the global config dict at the time of
        # _instance construction_.
        self._file_writer_class = file_writer_class
        camera_cls = camera_class if camera_class is not None else Camera
        #: The plays run so far, while their frames wait for the record;
        #: ``None`` when each play is drawn as the render reaches it.
        self._deferred: list[_Deferred] | None = None
        self._camera = camera_cls()
        #: The cameras told that a read of their picture draws the waiting
        #: plays first (:meth:`_hook`).
        self._hooked: list[Camera] = []
        #: Every camera the waiting plays paint into, by identity, though it
        #: left the scene's camera since: each is drawn through as the
        #: engine made it (:meth:`_draw_in_order`).
        self._painted: list[Camera] = []
        self._original_skipping_status = skip_animations
        self.skip_animations = skip_animations
        self.animations_hashes: list[str | None] = []
        self.num_plays = 0
        #: Whether the capture being made is a play's static picture.
        self._capturing_static = False
        self._clock = Fraction(0)
        self.static_image: PixelArray | None = None
        self.draws = DrawReuse(1)
        self.frame_runs: dict[int, tuple[int, ...]] = {}
        #: The scene being rendered (:meth:`init_scene`).
        self._scene: weakref.ref[Scene] | None = None
        self.drawn_by: tuple[workers.WorkerReport, ...] = ()
        self.worker_fallback: str | None = None
        self.frames_drawn: str | None = None
        #: Why the render drew before its scene's record was complete, once it
        #: did: the sticky live flag, set by :meth:`_draw_here` alone, and
        #: never cleared within the render.
        self._live: str | None = None
        #: Whether the scene's script is running, from :meth:`init_scene`
        #: until it has ended or stopped.
        self._running = False
        #: Whether the render's workers draw its frames once the script ends.
        self._by_workers = False
        #: The route a run carries from the complete record of a session of
        #: the same source (:meth:`carry`), if it carries one.
        self._carried: Route | None = None
        #: The route the plays are drawn on once the record is complete, and
        #: on ``gpu`` the pin of the device this process draws on.
        self._route: Route | None = None
        self._pin: dict[str, str] | None = None

    @property
    def camera(self) -> Camera:
        """The camera the scene's frames are drawn with. Put in its place
        while plays wait for the record, the plays are drawn first, with the
        camera they ran with, and the render draws each play as it runs from
        then on (:meth:`_draw_here`).
        """
        return self._camera

    @camera.setter
    def camera(self, camera: Camera) -> None:
        if self._deferred is not None and camera is not self._camera:
            if not self._deferred:
                # No play waits, so none is owed to the camera replaced (a
                # camera chosen in setup, say): the new one is told instead.
                self._unhook()
                self._painted.clear()
                self._camera = camera
                self._hook()
                return
            scene = self._scene() if self._scene is not None else None
            if scene is not None:
                self._draw_here(
                    scene, "the scene's code replaced the renderer's camera"
                )
        self._camera = camera

    def renew(self) -> None:
        """Start afresh for another execution of a scene: a new camera of
        the same class, no plays, the clock at zero, and nothing of an
        earlier render. A render that executes its scene again hands its own
        state to the renderer that draws the next execution
        (:meth:`render_state`, :meth:`resume`).
        """
        self._unhook()
        self.__init__(  # type: ignore[misc]
            self._file_writer_class,
            type(self.camera),
            self._original_skipping_status,
        )

    def render_state(self) -> tuple[str | None, Route | None]:
        """What of this renderer is its render's rather than its execution's:
        the live flag (:meth:`_draw_here`) and the route the render carries
        (:meth:`carry`). An execution again of the render's scene, drawn by
        this renderer renewed or by another, resumes it (:meth:`resume`).
        """
        return self._live, self._carried

    def resume(self, state: tuple[str | None, Route | None]) -> None:
        """Draw the execution about to run, its scene already initialised
        with this renderer, as the render whose :meth:`render_state` is
        ``state``: on the route it carries, and, where an earlier execution
        drew before its record was complete, live from its first play.
        """
        live, self._carried = state
        if live is None:
            return
        self._live = live
        self._stop_waiting()
        if self._by_workers:
            self._by_workers = False
            self._fall_back(live)

    def begin_script(self) -> None:
        """The scene's script is about to run, in a render: from here its
        plays wait for its record, and a read of the picture of a camera they
        paint into draws them first; unless the render is live
        (:meth:`resume`), which draws each play as it runs. A scene made and
        not rendered, or played outside a render, waits for nothing.
        """
        if self._live is not None or self._deferred is not None:
            return
        self._deferred = []
        self._hook()

    def _hook(self) -> None:
        """Tell every camera whose picture the waiting plays draw (the
        renderer's, and the cameras it paints into: a MultiCamera's display
        cameras) that a read of its picture draws them first. A camera once
        told stays told while plays wait, though it leaves the set: what it
        shows was painted by them.
        """
        for camera in drawn_cameras(self._camera):
            if not any(camera is each for each in self._hooked):
                _on_picture_read(camera, self._camera_read)
                self._hooked.append(camera)
            if not any(camera is each for each in self._painted):
                self._painted.append(camera)

    def _unhook(self) -> None:
        """No camera told by :meth:`_hook` is any longer."""
        for camera in self._hooked:
            _on_picture_read(camera, None)
        self._hooked.clear()

    def carry(self, route: Route) -> None:
        """Draw on ``route``, the route the complete record of a session of
        the same source chose, rather than on the route of this run's own
        record; and end the script at the last play of the range asked
        (``upto_animation_number``), whose record, a prefix of the scene's,
        could not choose one. The session server's ``clip`` and ``render``
        run so.
        """
        self._carried = route

    def init_scene(
        self,
        scene: Scene,
        session_spec: RenderSessionSpec,
        file_writer_settings: _SceneFileWriterSettings,
    ) -> None:
        self.file_writer: Any = self._file_writer_class(file_writer_settings)
        self._scene = weakref.ref(scene)
        self._running = True
        self._by_workers = False
        #: How many workers the render asked for, as it began.
        self._asked = config.render_workers
        self.drawn_by = ()
        self.worker_fallback = self.frames_drawn = None
        # A render begins with nothing of another's: an execution again of
        # the same render resumes its own (:meth:`resume`).
        self._live = self._carried = self._route = self._pin = None
        self._unhook()
        self._painted = []
        # Nothing waits before the script begins (:meth:`begin_script`).
        self._deferred = None
        if self._asked > 1:
            reason = self._no_workers(self.file_writer.output_spec)
            if reason is None:
                self._by_workers = True
            else:
                self._fall_back(reason)

    def _no_workers(self, output: Any) -> str | None:
        """Why a render of ``output`` draws its frames in its own process
        whatever its scene, or ``None``.
        """
        if not output.is_video:
            return "no video is written"
        if output.is_gif:
            return "a GIF is written from one stream of every frame"
        if output.save_sections:
            return "sections are saved, each joined from its plays' segments"
        if not config.disable_caching:
            return "caching is on: each play's segment is kept for later renders"
        return None

    def _fall_back(self, reason: str) -> None:
        """The render draws its frames in its own process, for ``reason``."""
        self.worker_fallback = reason
        logger.info(
            "Drawn in this process, not by %(n)s workers: %(reason)s.",
            {"n": self._asked, "reason": reason},
        )

    @property
    def time(self) -> float:
        """The scene clock as a float: the exact :attr:`clock`'s value."""
        return float(self._clock)

    @time.setter
    def time(self, value: float | Fraction) -> None:
        self._clock = exact(value)

    @property
    def clock(self) -> Fraction:
        """The scene clock, exactly."""
        return self._clock

    def play(
        self,
        scene: Scene,
        *args: Animation | Mobject | _AnimationBuilder,
        **kwargs: Any,
    ) -> None:
        """Run one play forward and record it; its frames are drawn from the
        record once the scene's record is complete, or now in a live
        execution (:meth:`_draw_here`).

        Skipping (a skipped section, ``-n``, a still output) and cached frames
        leave the play's frames undrawn; the play runs all the same, so what
        follows it never depends on whether it was drawn.
        """
        # Reset skip_animations to the original state.
        # Needed when rendering only some animations, and skipping others.
        self.skip_animations = self._original_skipping_status
        self.update_skipping_status()
        timeline = scene._arachne_timeline
        if self._deferred is not None:
            if not timeline.draws:
                # A run that draws nothing has nothing to wait for.
                self._stop_waiting()
            elif timeline.draws_live is not None:
                self._draw_here(scene, timeline.draws_live)
            else:
                self._camera_code(scene)

        # The scene as the script called the play, before it adds what the
        # animations animate.
        scene._arachne_timeline.calling()
        scene.compile_animation_data(*args, **kwargs)
        skipped = self.skip_animations
        cache_key: str | None = None
        if skipped:
            logger.debug(f"Skipping animation {self.num_plays}")
        elif config["disable_caching"]:
            logger.info("Caching disabled.")
            cache_key = uncached_key(self.num_plays)
        else:
            assert scene.animations is not None
            cache_key = get_hash_from_play_call(
                scene,
                self.camera,
                scene.animations,
                scene.mobjects,
                backend="cairo",
                encoder_fingerprint=video_encoder_fingerprint(
                    scene.session_spec.video_encoder,
                ),
                renderer_state=(*self._grid_phase(scene), *self._painter_state()),
            )

        fps = exact(self.camera.frame_rate)
        refusal = timeline.refusal()
        if refusal is not None:
            # The record can't draw this camera's frames: draw them as the
            # play runs, as CE does.
            self._draw_here(
                scene,
                f"play {self.num_plays} is drawn as it runs ({refusal})",
                refusal,
            )
            self._play_live(scene, skipped, cache_key, fps)
            return
        manager = scene.manager
        if timeline.draws and (manager is None or not manager.reexecutes):
            # Played outside a render: a refusal found midway could not be
            # drawn as it runs in another execution.
            self._draw_here(
                scene,
                f"play {self.num_plays} is drawn as it runs ({UNREPEATABLE})",
                UNREPEATABLE,
            )
            self._play_live(scene, skipped, cache_key, fps, UNREPEATABLE)
            return
        play = timeline.play(skipped=skipped, cache_key=cache_key)
        if timeline.draws:
            # Before anything of the play is looked up or drawn.
            self._refuse(timeline.ensure_record())

        frames = frames_in(play.start, play.end, fps)
        if not frames:
            # A play shorter than the gap between two frames shows in none.
            cache_key = None
        draw = cache_key is not None and timeline.draws
        if draw and play.draw_refusal is not None:
            # A mobject the record can't draw joined while the play ran: its
            # frames are drawn as the scene runs, in an execution that knows.
            raise Reexecute(play.index, play.draw_refusal)
        each = _Deferred(
            self.num_plays,
            play,
            frames,
            cache_key if timeline.draws else None,
            _DrawConfig.now(),
        )
        if self._deferred is not None:
            # Its place among the segments, and in its section, is taken
            # now; it is looked up and drawn once the record is complete,
            # by the render's workers or here, in order.
            self._register_play(cache_key)
            self._deferred.append(each)
            self._keep_static(None, each.drawing)
            # The cameras its frames paint into, display cameras the script
            # added among them.
            self._hook()
        else:
            # A live execution: looked up and drawn now, as CE draws it.
            drawn = self._looked_up(each)
            self._register_play(cache_key)
            self._draw_one(scene, each, drawn)
        logger.debug(
            "List of the first few animation hashes of the scene: %(h)s",
            {"h": str(self.animations_hashes[:5])},
        )
        self.num_plays += 1

    def _keep_static(self, static: PixelArray | None, drawing: _DrawConfig) -> None:
        """As in CE, a frozen frame's static picture (``static``) stays the
        renderer's background after it (what update_frame draws over), and no
        other play's does; with the static layer off, none does.
        """
        self.static_image = static if drawing.static_layer else None

    def _draw_still(
        self, scene: Scene, play: PlayRecord, drawing: _DrawConfig
    ) -> PixelArray | None:
        """Draw the static picture of a frozen frame whose frames are not
        drawn, under ``drawing``, and return it. A stack draws every frame
        whole, and has none.
        """
        if self._on_gpu():
            return None
        with Drawing(
            scene._arachne_timeline.ensure_record(),
            static_layer=drawing.static_layer,
            draw_path=drawing.draw_path,
        ) as painting:
            return painting.static(play)

    def _on_gpu(self) -> bool:
        """Whether the plays are drawn on the ``gpu`` route."""
        return self._route is not None and self._route.name == "gpu"

    def _stacked(
        self, record: Any, drawing: _DrawConfig, reuse: DrawReuse | None = None
    ) -> Drawing:
        """The drawing frames of ``record`` are drawn with on the ``gpu``
        route, under ``drawing``: a stack on this process's device (opened
        at its first frame; a forked worker opens its own), which must be
        the device the render was pinned to (else :class:`.PinMoved`).
        """
        from ..compose import device
        from ..compose.stack import Stack

        assert self._route is not None
        camera = self.camera
        opened = device.compositor(camera.pixel_width, camera.pixel_height)
        if opened is None:
            raise routing.GpuRequired(self._route.capabilities)
        if self._pin is not None and dict(opened.pin) != self._pin:
            # Nothing is drawn under keys naming a device that did not draw.
            raise device.PinMoved(self._pin, opened.pin)
        # A stack's drawing takes no frame from ``reuse`` and keeps none in it.
        return Drawing(
            record,
            static_layer=drawing.static_layer,
            draw_path="cairo",
            reuse=reuse,
            stack=Stack(opened, record),
        )

    def _play_live(
        self,
        scene: Scene,
        skipped: bool,
        cache_key: str | None,
        fps: Fraction,
        reason: str | None = None,
    ) -> None:
        """Run one play of a scene whose record can't draw its frames
        (``Record.refusal``), or that is drawn as it runs for ``reason``,
        drawing each frame from the live scene while the play runs.
        """
        timeline = scene._arachne_timeline
        draw = cache_key is not None and timeline.draws
        if draw and self.file_writer.is_already_cached(cache_key):
            draw = False
        live = None
        opened = False
        if draw:
            # What the scene's code found so far refuses the frames before
            # one is written.
            self._refuse_found(timeline.ensure_record())
            # The play's segment opens at its first frame: a stop condition
            # can end the play before the frame grid reaches it, and then it
            # has no segment, like a frameless play drawn from the record.
            # Whether it has frames is known only once it has run: its
            # play_internal decides its span.

            def write(pixels: PixelArray, repeat: int) -> None:
                nonlocal opened
                if not opened:
                    opened = True
                    # Registered before the segment opens, which looks its
                    # path up by play index.
                    self._register_play(cache_key)
                    self.file_writer.begin_animation(
                        True, animation_index=self.num_plays
                    )
                self.file_writer.write_frame(pixels, repeat=repeat)

            def check() -> None:
                # Each capture of the play, before anything of it is painted:
                # what the scene's code found first, as at every other point.
                self._refuse(timeline.ensure_record())

            live = LiveFrames(scene, fps, write, check=check)
        play = timeline.play(
            skipped=skipped, cache_key=cache_key, live=live, live_reason=reason
        )
        if timeline.draws:
            self._refuse(timeline.ensure_record())
        if opened:
            self.file_writer.end_animation(True)
        else:
            self._register_play(cache_key if not draw else None)
        self.static_image = live._static if live is not None and play.held else None
        self.num_plays += 1

    def _register_play(self, cache_key: str | None) -> None:
        """Give the play about to be drawn its place in the writer's list of
        segments (``None``: no segment) and in the list of play hashes.
        """
        # adding None as a partial movie file will make file_writer ignore the latter.
        self.file_writer.add_partial_movie_file(cache_key)
        self.animations_hashes.append(cache_key)

    def _grid_phase(self, scene: Scene) -> tuple[str, str]:
        """Where the play about to run falls on the frame grid and on the tick:
        a cached play's frames are only reusable at the same phases.
        """
        start = scene.time
        fps = exact(self.camera.frame_rate)
        return (str((start * fps) % 1), str((start * TICK_RATE) % 1))

    def _painter_state(self) -> tuple[str, ...]:
        """The painter a play's frames are asked of, where it is not Cairo: a
        segment drawn on the core is not Cairo's, and a render on one path
        never reuses the other's (a scene the core refused is drawn on Cairo
        again from its start, past the core's segments of the plays before).
        Cairo's two paths draw the same pixels, so share their segments.
        """
        from ..frame_ir.painter import scene_path

        return ("core",) if scene_path(self.camera, config.draw_path) == "core" else ()

    def _draw_play(
        self,
        scene: Scene,
        play: PlayRecord,
        frames: list[Fraction],
        drawing: _DrawConfig,
        number: int | None = None,
    ) -> PixelArray | None:
        """Draw the play's frames, one per instant of the frame grid in its
        span, from its recorded samples, under ``drawing``, and return its
        static picture. ``number`` is the play's index in the render, by
        default the play being run.
        """
        record = scene._arachne_timeline.ensure_record()
        self._refuse_found(record)
        if number is None:
            number = self.num_plays
        self.file_writer.begin_animation(True, animation_index=number)
        reuse = self.draws if drawing.draw_reuse else None
        runs: list[int] = []
        if self._on_gpu():
            painting = self._stacked(record, drawing, reuse)
        else:
            painting = Drawing(
                record,
                static_layer=drawing.static_layer,
                draw_path=drawing.draw_path,
                reuse=reuse,
            )
        with painting:
            # A stack draws every frame whole: no static picture.
            static = painting.static(play) if painting.stack is None else None
            if play.held:
                pixels = painting.sample(play, play.samples[0], static)
                self.file_writer.write_frame(pixels, repeat=len(frames))
                runs.append(len(frames))
            else:
                for t in frames:
                    pixels = painting.sample(play, play.capture_at(t), static)
                    # One write per frame, reused or drawn.
                    self.file_writer.write_frame(pixels)
                    if runs and painting.reused:
                        runs[-1] += 1
                    else:
                        runs.append(1)
        self.file_writer.end_animation(True)
        self.frame_runs[play.index] = tuple(runs)
        return static

    def _looked_up(self, each: _Deferred) -> bool:
        """Whether the frames of ``each`` are to be drawn: it has a segment,
        and the cache holds none under its key, looked up now.
        """
        if each.key is None:
            return False
        if self.file_writer.is_already_cached(each.key):
            logger.info(
                f"Animation {each.number} : Using cached data (hash : %(hash_current_animation)s)",
                {"hash_current_animation": each.key},
            )
            return False
        return True

    def _draw_one(self, scene: Scene, each: _Deferred, drawn: bool) -> None:
        """Draw the frames of ``each`` when ``drawn``, else a frozen frame's
        static picture alone (CE draws it whatever it skips), and keep the
        static picture it leaves as the renderer's background.
        """
        play = each.play
        static = None
        if drawn:
            static = self._draw_play(
                scene, play, each.frames, each.drawing, each.number
            )
        elif play.held and play.static and scene._arachne_timeline.draws:
            static = self._draw_still(scene, play, each.drawing)
        self._keep_static(static if play.held else None, each.drawing)

    # Drawing before the record is complete

    def _draw_here(self, scene: Scene, reason: str, cause: str | None = None) -> None:
        """The execution draws before its scene's record is complete, for
        ``reason`` (``cause``, when given, is what a refusal names): the one
        place the render's live flag is set. The plays run so far, which wait
        for the record, are drawn now, in this process, in order, as each
        would have been drawn when it ran, and every later play as the render
        reaches it. A GPU-only capability the record holds, or gains later,
        is refused (``render.gpu_live``) before anything is drawn.

        Its callers: a play the record can't draw, a play outside a render
        that can execute its scene again, the scene's code reading a frame
        through the renderer (:meth:`_frame_read`) or writing one
        (:meth:`add_frame`), a read of the camera's picture
        (:meth:`_camera_read`), the scene's code drawing through its camera
        (:meth:`_camera_code`) or putting another in its place
        (:attr:`camera`), and a run that draws as it runs from its first
        play (``Recorder.draws_live``). An execution again of a render that
        set it is live from its start (:meth:`resume`). Once the script has
        ended, nothing waits and nothing is set.
        """
        if not self._running:
            return
        timeline = scene._arachne_timeline
        deferred = self._deferred
        self._stop_waiting()
        if not timeline.draws:
            # It draws nothing, and so draws nothing early.
            return
        if self._live is None:
            self._live = cause or reason
        if timeline.record is not None:
            self._refuse(timeline.record)
        if self._by_workers:
            self._by_workers = False
            self._fall_back(reason)
        if deferred:
            self._draw_in_order(scene, deferred)

    def _stop_waiting(self) -> None:
        """Nothing of the render waits for the record from now on."""
        self._deferred = None
        self._unhook()

    def _camera_code(self, scene: Scene) -> None:
        """Before a play waits for the record: a camera the scene's code
        draws through (a camera method or display function it replaced, a
        camera class of its own: :func:`~.frame_ir.painter.user_camera`)
        runs that code at each frame, which a record does not hold and which
        can read the scene as the script leaves it. The play, and every one
        after it, is drawn as it runs (:meth:`_draw_here`); the plays that
        waited are drawn first, with the engine's camera they ran with
        (:meth:`_draw_in_order`).
        """
        from ..frame_ir.painter import user_camera

        own = user_camera(self.camera)
        if own is not None:
            self._draw_here(
                scene,
                f"the scene's code draws through its camera ({own[1].rstrip(',')})",
            )

    def _frame_read(self) -> None:
        """The scene's code reads a frame through the renderer while plays
        wait: draw the render here from now on, those plays first, so that
        the frame it reads, and every frame after it, are the ones a render
        drawing each play as it runs draws.
        """
        if self._deferred is None:
            return
        scene = self._scene() if self._scene is not None else None
        assert scene is not None
        self._draw_here(scene, "the scene's code reads a frame")

    def _camera_read(self) -> None:
        """The scene's code reads the camera's picture (``pixel_array``,
        ``get_image``, a capture) while plays wait: as :meth:`_frame_read`.
        """
        if self._deferred is None:
            return
        scene = self._scene() if self._scene is not None else None
        if scene is None:
            return
        self._draw_here(scene, "the scene's code reads its camera's picture")

    def abandon(self) -> None:
        """The script stopped on an error: nothing of it is drawn."""
        self._running = False
        self._stop_waiting()

    def _draw_in_order(
        self,
        scene: Scene,
        deferred: Sequence[_Deferred],
        drawn: Sequence[bool] | None = None,
    ) -> None:
        """Draw ``deferred`` in this process, in order, each looked up in the
        cache just before it is drawn (a key repeating an earlier play's
        then finds that play's segment, in flight or written), or as
        ``drawn`` says where it was looked up already; leaving the renderer
        and its camera as drawing each as it ran would have. Each ran with
        its cameras running the engine's code alone (:meth:`_camera_code`),
        and is drawn so, whatever the script did to them since.
        """
        cameras = list(self._painted)
        for camera in drawn_cameras(self.camera):
            if not any(camera is each for each in cameras):
                cameras.append(camera)
        with as_the_engine_made(cameras):
            # Mapping draws a frame of the record too, which decides the
            # scene's path (frame_ir.painter.camera_path): with the camera
            # the plays ran with.
            self._map_as_rendered(scene)
            for index, each in enumerate(deferred):
                found = self._looked_up(each) if drawn is None else drawn[index]
                self._draw_one(scene, each, found)

    # Drawing once the record is complete

    def _draw_recorded(self, scene: Scene) -> None:
        """Once the scene's script has ended, its record complete, and its
        route chosen (:meth:`check_finished`, which refuses a ``gpu`` route
        on a host with no GPU before anything is looked up, drawn or
        written): look each play up in the cache, under its key qualified by
        the route, and draw it, in this process or by the render's workers.
        """
        deferred = self._deferred
        assert deferred is not None
        self._stop_waiting()
        if self._on_gpu():
            deferred = self._qualified(deferred, routing.cache_token("gpu", self._pin))
        by_workers = self._by_workers
        if by_workers and any(
            each.key is not None and not is_uncached(each.key) for each in deferred
        ):
            # Caching was turned on while the script ran: a play's segment
            # may be in the cache, or another play's in this render.
            by_workers = False
            self._fall_back(
                "caching is on for a play: its segment is looked up as it is drawn"
            )
        try:
            if by_workers:
                self._draw_by_workers(scene, deferred)
            else:
                self._draw_in_order(scene, deferred)
        except BaseException:
            # A segment being written is not finished.
            self.file_writer.abort_encode_jobs()
            raise

    @staticmethod
    def _route_of(record: Any) -> Route:
        """The route of the scene's complete ``record`` (none: ``cpu``)."""
        from ..compose.session import Route

        if record is None or not routing.ever_declared():
            return Route("cpu", {})
        return Route.of(record)

    def _qualified(self, deferred: Sequence[_Deferred], token: str) -> list[_Deferred]:
        """``deferred`` with each play's key qualified by ``token``, the
        route's (:func:`.routing.cache_token`), and the segments already
        planned for them, in the writer's list, its sections' and the list
        of play hashes, renamed to match: nothing drawn on one route or
        under one pin is reused on another. A key of a play drawn with
        caching off names no segment of the cache, and stays as it is.
        """
        renamed: dict[str, str] = {}
        qualified = []
        for each in deferred:
            key = each.key
            if key is not None and not is_uncached(key):
                renamed[key] = f"{key}_{token}"
                each = replace(each, key=renamed[key])
            qualified.append(each)
        self.file_writer.rename_segments(renamed)
        self.animations_hashes = [
            renamed.get(key, key) if key is not None else None
            for key in self.animations_hashes
        ]
        return qualified

    def _draw_by_workers(self, scene: Scene, deferred: Sequence[_Deferred]) -> None:
        """Draw the plays of the scene: cut into contiguous ranges balanced
        by what each play costs to draw and encode, each range drawn and
        encoded into a stream of its own by a worker forked for it, the
        streams joined in play order as the render finishes. A render with
        one play to draw, a camera whose drawing runs code no record holds,
        a thread alive beside this one, or on the ``gpu`` route a process
        that has used its device (:func:`.compose.device.in_use`), from
        which a forked worker can open none, draws them here instead. Its
        plays are drawn with caching off, so none is found in the cache, and
        each is looked up first.
        """
        looked = [self._looked_up(each) for each in deferred]
        drawn = [each for each, found in zip(deferred, looked, strict=True) if found]
        if not drawn:
            return
        gaps = self.file_writer.video_encoder.gaps
        costs = [1 if gaps and each.play.held else len(each.frames) for each in drawn]
        spans = workers.ranges(costs, self._asked)
        reason = self._refused_by_workers(scene, len(spans))
        if reason is None:
            # The render's encoders are all done, and the progress bars'
            # monitor stopped: no thread of its own is left, and nothing it
            # encodes is half written.
            self.file_writer.join_all_encode_jobs()
            _stop_progress_monitor()
            alive = workers.threads_alive()
            if alive:
                reason = (
                    "a thread other than the render's is alive, beside which"
                    f" no worker is forked: {', '.join(alive)}"
                )
            elif self._on_gpu():
                from ..compose import device

                if device.in_use():
                    # Its device was used here (by an earlier render, or
                    # code of its own), and a forked worker can open none.
                    reason = (
                        "this process has used its GPU device, and a worker"
                        " forked from it can open none"
                    )
        if reason is not None:
            self._fall_back(reason)
            self._draw_in_order(scene, deferred, looked)
            return
        writer = self.file_writer
        writer.cut_streams_before({drawn[start].number for start, _ in spans})
        tasks = [
            functools.partial(self._draw_range, scene, drawn[start:stop], len(spans))
            for start, stop in spans
        ]
        try:
            results = workers.run(tasks)
        except workers.WorkerFailed as failed:
            writer.discard_streams()
            from ..frame_ir.extract import Unable

            if failed.kind == f"{Unable.__module__}.{Unable.__qualname__}":
                # The core refused a frame: the render draws the scene on
                # Cairo instead, as it would have had it drawn it here.
                raise Unable(failed.message) from failed
            from ..compose.device import PinMoved

            if isinstance(failed.error, (routing.refusals.Refusal, PinMoved)):
                # A worker could not draw on the route (its device would not
                # open, or opened on another adapter than the pin's): the
                # render's own failure, as raised there.
                raise failed.error from failed
            raise
        except BaseException:
            writer.discard_streams()
            raise
        self._took(drawn, spans, results)

    def _refused_by_workers(self, scene: Scene, ranges: int) -> str | None:
        """Why the scene's frames are drawn in this process once it has run,
        cut into ``ranges`` ranges, or ``None``: one range to draw, or a
        camera whose drawing runs code at each frame that can read what no
        record holds, which a process drawing after the scene ran would
        read as the scene left it.
        """
        from ..frame_ir.painter import user_camera
        from ..timeline.draw import _paints_its_list

        if ranges < 2:
            return "one play to draw"
        camera = self.camera
        if not _paints_its_list(camera):
            return (
                f"its camera, a {type(camera).__name__}, is not one of the"
                " engine's flat, moving and 3D cameras, whose frames are drawn"
                " from the record alone"
            )
        own = user_camera(camera)
        if own is not None:
            return f"the scene's code draws through its camera ({own[1].rstrip(',')})"
        replaced = scene._arachne_timeline.ensure_record().camera_replaced
        if replaced:
            names = ", ".join(each.qualname for each in replaced)
            return f"the scene's code replaced its camera's {names}"
        return None

    def _map_as_rendered(self, scene: Scene) -> None:
        """Make the camera map paths around the centre the render's first
        path draw froze (:func:`.timeline.mapping.freeze_mapping_centre`),
        whatever this process drew first. Frames drawn out of the render's
        order (a worker's range, the plays that waited for the workers once
        the camera has drawn) then map as one process drawing every frame in
        order maps them.
        """
        from ..timeline.mapping import freeze_mapping_centre

        freeze_mapping_centre(scene._arachne_timeline.ensure_record())

    def _draw_range(
        self, scene: Scene, deferred: Sequence[_Deferred], count: int
    ) -> dict[str, Any]:
        """In one of ``count`` workers: draw and encode the plays of
        ``deferred``, a contiguous range of the render's, into the stream
        planned for them, as the render's own process would have drawn
        them; what it drew, as a JSON form.

        The worker begins where the render left off, the scene run: each
        play's frames, and its static picture, are drawn from the record
        alone, mapped as the render maps them (:meth:`_map_as_rendered`).
        """
        from ..frame_ir.lint import raised
        from ..server import registry

        writer = self.file_writer
        writer.video_encoder = with_thread_share(writer.video_encoder, count)
        self._map_as_rendered(scene)
        found = len(raised)
        writer.take_stream(deferred[0].number)
        frames = 0
        for each in deferred:
            self._draw_play(scene, each.play, each.frames, each.drawing, each.number)
            frames += len(each.frames)
        writer.join_all_encode_jobs()
        return {
            "frame_runs": [
                [each.play.index, list(self.frame_runs[each.play.index])]
                for each in deferred
            ],
            "frames": frames,
            "peak_mb": registry._rss_mb(),
            "findings": [[f.code, f.subject, f.message] for f in raised[found:]],
        }

    def _took(
        self,
        drawn: Sequence[_Deferred],
        spans: Sequence[tuple[int, int]],
        results: Sequence[dict[str, Any]],
    ) -> None:
        """Take what the workers drew (``results``, one per range of
        ``spans`` over ``drawn``) as the render's own.
        """
        from ..frame_ir.lint import Finding, raised

        reports = []
        for (start, stop), result in zip(spans, results, strict=True):
            for index, runs in result["frame_runs"]:
                self.frame_runs[index] = tuple(runs)
            for code, subject, message in result["findings"]:
                # Logged where the worker raised it.
                finding = Finding(code, subject, message)
                if finding not in raised:
                    raised.append(finding)
            reports.append(
                workers.WorkerReport(
                    first=drawn[start].number,
                    last=drawn[stop - 1].number,
                    frames=result["frames"],
                    peak_mb=result["peak_mb"],
                )
            )
        self.drawn_by = tuple(reports)
        for index, report in enumerate(reports):
            logger.info(
                "Worker %(index)s drew plays %(first)s to %(last)s: %(frames)s"
                " frames, at most %(peak).0f MB.",
                {
                    "index": index,
                    "first": report.first,
                    "last": report.last,
                    "frames": report.frames,
                    "peak": report.peak_mb,
                },
            )
        logger.info(
            "%(n)s workers drew the render, at most %(peak).0f MB in all.",
            {"n": len(reports), "peak": sum(r.peak_mb for r in reports)},
        )

    def update_frame(  # TODO Description in Docstring
        self,
        scene: Scene,
        mobjects: Iterable[Mobject] | None = None,
        include_submobjects: bool = True,
        ignore_skipping: bool = True,
        **kwargs: Any,
    ) -> None:
        """Update the frame.

        Parameters
        ----------
        scene

        mobjects
            list of mobjects

        include_submobjects

        ignore_skipping

        **kwargs
        """
        if self.skip_animations and not ignore_skipping:
            return
        self._frame_read()
        if not mobjects:
            mobjects = list_update(
                scene.mobjects,
                scene.foreground_mobjects,
            )
        kwargs["include_submobjects"] = include_submobjects
        from ..frame_ir.live import live

        # A play's static picture is told apart from its frames: the core
        # watches the first of each (``LivePainter._sample``). The picture the
        # frame starts on is set within, so the frame is described over it.
        play = ("static", self.num_plays) if self._capturing_static else self.num_plays
        roots = list_update(scene.mobjects, scene.foreground_mobjects)
        with live(self.camera, self.clock, play=play, roots=roots):
            if self.static_image is not None:
                self.camera.set_frame_to_background(self.static_image)
            else:
                self.camera.reset()
            self.camera.capture_mobjects(mobjects, **kwargs)

    def render(
        self,
        scene: Scene,
        time: float,
        moving_mobjects: Iterable[Mobject] | None = None,
    ) -> None:
        self.update_frame(scene, moving_mobjects)
        self.add_frame(self.get_frame())

    def get_frame(self) -> PixelArray:
        """Gets the current frame as NumPy array.

        Returns
        -------
        PixelArray
            NumPy array of pixel values of each pixel in screen.
            The shape of the array is height x width x 3.
        """
        self._frame_read()
        return self.camera.pixel_array.copy()

    def add_frame(self, frame: PixelArray, num_frames: int = 1) -> None:
        """Adds a frame to the video_file_stream

        Parameters
        ----------
        frame
            The frame to add, as a pixel array.
        num_frames
            The number of times to add frame.

        The scene clock is the timeline's: writing frames does not move it.
        Written while plays wait, it is written after them: they are drawn
        first, and the render is drawn here from then on.
        """
        if self.skip_animations:
            return
        if self._deferred is not None:
            scene = self._scene() if self._scene is not None else None
            if scene is not None:
                self._draw_here(scene, "the scene's code writes a frame")
        self.file_writer.write_frame(frame, repeat=num_frames)

    def freeze_current_frame(self, duration: float) -> None:
        """Adds a static frame to the movie for a given duration. The static frame is the current frame.

        Parameters
        ----------
        duration
            [description]
        """
        dt = 1 / self.camera.frame_rate
        self.add_frame(
            self.get_frame(),
            num_frames=int(duration / dt),
        )

    def show_frame(self, scene: Scene) -> None:
        """Opens the current frame in the Default Image Viewer
        of your system.
        """
        self.update_frame(scene, ignore_skipping=True)
        self.camera.get_image().show()

    def save_static_frame_data(
        self,
        scene: Scene,
        static_mobjects: Iterable[Mobject],
    ) -> PixelArray | None:
        """Compute and save the static frame, that will be reused at each frame
        to avoid unnecessarily computing static mobjects.

        Parameters
        ----------
        scene
            The scene played.
        static_mobjects
            Static mobjects of the scene. If None, self.static_image is set to None.

        Returns
        -------
        PixelArray | None
            The static image computed. The return value is None if there are no static mobjects in the scene.
        """
        self.static_image = None
        if not static_mobjects:
            return None
        self._capturing_static = True
        try:
            self.update_frame(scene, mobjects=static_mobjects)
        finally:
            self._capturing_static = False
        self.static_image = self.get_frame()
        from ..frame_ir.live import keep_static_picture

        keep_static_picture(self.camera, self.static_image)
        return self.static_image

    def update_skipping_status(self) -> None:
        """This method is used internally to check if the current
        animation needs to be skipped or not. It also checks if
        the number of animations that were played correspond to
        the number of animations that need to be played, and
        raises an EndSceneEarlyException if they don't correspond.
        """
        # there is always at least one section -> no out of bounds here
        if self.file_writer.sections[-1].skip_animations:
            self.skip_animations = True
        if self.file_writer.output_spec.is_still:
            self.skip_animations = True
        if (
            config.from_animation_number > 0
            and self.num_plays < config.from_animation_number
        ):
            self.skip_animations = True
        if (
            config.upto_animation_number >= 0
            and self.num_plays > config.upto_animation_number
        ):
            self.skip_animations = True
            if self._carried is not None or self.file_writer.output_spec.is_still:
                # A run carrying its route ends at its range's last play, and
                # so does a still of a range, which shows the scene as the
                # range left it, torn down: each is drawn on the route of what
                # it shows, the record of that prefix, or the one carried.
                raise EndSceneEarlyException()
            # A video of a range executes the rest of the script, skipped, so
            # that its record is complete and chooses the route.

    def check_finished(self, scene: Scene) -> None:
        """Refuse a render of its scene as its script ends, before anything
        else of its end (:meth:`_refuse`): for what its code found; in a live
        render, for a GPU-only capability in any capture, its final one
        included; in one that waited for its record, for a ``gpu`` route on
        a host with no GPU. That route, chosen here once from the complete
        record (or the one the run carries), is the one its plays are
        looked up and drawn on.
        """
        # The script has ended: nothing it does is left to draw early, and a
        # read of a camera's picture after, the render refused, draws nothing.
        self._running = False
        self._unhook()
        timeline = scene._arachne_timeline
        if not timeline.draws:
            return
        if timeline.record is not None:
            # What the scene's code found, after its last play too.
            self._refuse(timeline.record)
        if self._deferred is None or self._route is not None:
            return
        route = self._carried
        if route is None:
            route = self._route_of(timeline.record)
        if route.name == "gpu":
            from ..compose import device

            if self._by_workers:
                # The device is named in a child forked from this process,
                # which keeps no thread beside the render's (the bars'
                # monitor starts again with the next bar).
                _stop_progress_monitor()
            pin = device.pin()
            if pin is None:
                raise routing.GpuRequired(route.capabilities)
            self._pin = pin
        self._route = route

    def scene_finished(self, scene: Scene) -> None:
        # The scene as its script left it, before its last frame is drawn
        # (by the render's workers too) and anything is assembled.
        self.check_finished(scene)
        self._running = False
        if self._deferred is not None:
            if scene._arachne_timeline.draws:
                self._draw_recorded(scene)
            else:
                self._stop_waiting()
        output = self.file_writer.output_spec
        final = None
        if self.num_plays and (output.is_video or output.is_image_sequence):
            self.file_writer.finish()
        elif not self.num_plays:
            final = self._draw_final(scene)

        # Automatically selected video output falls back to a last-frame PNG
        # when a scene has no play calls.
        if output.is_still or (not self.num_plays and output.fallback_to_still):
            if self.num_plays:
                final = self._draw_final(scene)
            # A stack's frame is its own, not the camera's picture.
            self.file_writer.save_image(
                final if self._on_gpu() and final is not None else self.get_frame()
            )
        # Once every frame is drawn and written: a render that raised says
        # nothing of how it drew.
        if scene._arachne_timeline.draws:
            self._report_drawn()

    def _report_drawn(self) -> None:
        """Say how the render's frames were drawn (:attr:`frames_drawn`),
        when it asked for workers (as its render began) or drew on the
        ``gpu`` route: so that a render drawn in its own process is never
        read as one its workers drew.
        """
        asked = self._asked
        route = "gpu" if self._on_gpu() else "cpu"
        if asked <= 1 and route == "cpu":
            return
        line = f"frames drawn: route={route} workers={len(self.drawn_by)} asked={asked}"
        if asked > 1 and not self.drawn_by:
            reason = self.worker_fallback
            if reason is None:
                # Asked for, and no reason to draw here: nothing was left for
                # them to draw.
                reason = "no play has a frame to draw"
            line += f' fallback="{reason}"'
        self.frames_drawn = line
        logger.info("%(line)s", {"line": line})

    def _refuse(self, record: Any) -> None:
        """Refuse a render as far as its scene has run: for what its code
        found that refuses drawing it (:meth:`_refuse_found`), the scene's
        own error on every host, first; then for a GPU-only capability
        (:func:`.compose.guard.check_render`).
        """
        self._refuse_found(record)
        carried = self._carried
        if self._live is not None and carried is not None and carried.name == "gpu":
            # A prefix of a gpu-route scene, drawn before its record ended.
            raise routing.GpuLive(carried.capabilities, self._live)
        check_render(record, self._live)

    @staticmethod
    def _refuse_found(record: Any) -> None:
        """Raise what the scene's code found for the lint that refuses
        drawing (:func:`~arachne.lint.raised.found`), in a run that writes
        files. A run that writes none (a session's, and the forward runs
        that answer its states and lint) draws on: a session refuses a
        request for pictures itself.
        """
        if record.bridge.calls and not config.dry_run:
            from ..lint.raised import refuse_drawing

            refuse_drawing(record)

    def _draw_final(self, scene: Scene) -> PixelArray | None:
        """Draw the scene as its script left it into the camera: from the
        record's final capture once the run has ended; its pixels, ``None``
        when drawn from the live scene.
        """
        self.static_image = None
        record = scene._arachne_timeline.record
        if record is None or record.final is None or record.refusal is not None:
            # Nothing recorded, or a camera the record can't draw: the live
            # scene is the script's last state.
            self.update_frame(scene)
            return None
        if self._on_gpu():
            with self._stacked(record, _DrawConfig.now()) as drawing:
                return drawing.final()
        with Drawing(record) as drawing:
            return drawing.final()
