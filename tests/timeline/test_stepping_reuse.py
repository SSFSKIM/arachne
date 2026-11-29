"""What the speed levers save on the stepping route, and that they change
nothing a frame or the record shows.

With the levers on, a ticked play reuses its stepping plan while the
structure it was made for holds (:class:`.ticking.Structure`), rather than
reading the structure anew at every stepping tick; and a tick no frame
reads observes the camera's inputs only when observing them calls the
scene's code. Each scene here renders the same frames and keeps the same
record with the levers on and off, and with :data:`.ticking.CHECKS` on a
reuse broken on purpose raises.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import arachne
from arachne import (
    DOWN,
    LEFT,
    RED,
    RIGHT,
    UP,
    Dot,
    MovingCameraScene,
    Scene,
    Square,
    ValueTracker,
    VGroup,
    always_redraw,
)
from arachne.timeline import draw, recorder, ticking
from arachne.timeline.draw import CameraExtras
from arachne.timeline.recorder import PlayRun

from . import camera_scenes
from .conftest import render


class Restless(Scene):
    """Two ticked plays whose structure changes at ticks no frame reads and
    at ticks one does: a dt updater adds to a group, edits the group's list
    in place (an item appended, an item replaced), removes from it, adds and takes a member's updater, suspends
    and resumes another mobject, and adds and removes a root; a redraw
    rebuilds a mobject at every frame.
    """

    def construct(self):
        clock = ValueTracker(0)
        clock.add_updater(lambda m, dt: m.increment_value(dt))
        spinner = Square(side_length=0.6).shift(LEFT * 2)
        spinner.add_updater(lambda m, dt: m.rotate(dt))
        follower = Dot(radius=0.06)
        follower.add_updater(lambda m: m.next_to(spinner, UP, buff=0.1))
        orbit = Dot(UP * 1.2, color=RED, radius=0.06)
        orbit.add_updater(lambda m, dt: m.shift(dt * RIGHT))
        group = VGroup(Dot(RIGHT, radius=0.06), Dot(RIGHT * 1.4, radius=0.06))
        extra = Dot(DOWN, radius=0.06)
        late = Dot(DOWN + LEFT, radius=0.06)
        appended = Dot(DOWN + RIGHT, radius=0.06)
        swapped = Dot(RIGHT * 1.8, radius=0.06)
        scene = self

        def drift(m, dt):
            m.shift(dt * 0.4 * UP)

        def edit(m, dt):
            m.shift(dt * 0.1 * RIGHT)
            t = clock.get_value()
            if 0.2 <= t < 0.5 and extra not in group.submobjects:
                group.add(extra)
            if t >= 0.3 and appended not in group.submobjects:
                group.submobjects.append(appended)
            if t >= 0.5 and extra in group.submobjects:
                group.remove(extra)
            if t >= 0.6 and group.submobjects[0] is not swapped:
                group.submobjects[0] = swapped
            if 0.35 <= t < 0.7 and drift not in extra.updaters:
                extra.add_updater(drift)
            if t >= 0.7 and drift in extra.updaters:
                extra.remove_updater(drift)
            if 0.4 <= t < 0.8 and not orbit.updating_suspended:
                orbit.suspend_updating()
            if t >= 0.8 and orbit.updating_suspended:
                orbit.resume_updating()
            if 0.55 <= t < 1.4 and late not in scene.mobjects:
                scene.add(late)
            if t >= 1.4 and late in scene.mobjects:
                scene.remove(late)

        editor = Dot(LEFT * 3, radius=0.05)
        editor.add_updater(edit)
        redrawn = always_redraw(
            lambda: Dot(spinner.get_center() + DOWN, radius=0.05 + 0.02 * len(group))
        )
        self.add(clock, spinner, follower, orbit, group, editor, redrawn)
        self.wait(1)
        self.play(group.animate.shift(UP * 0.5), run_time=1)


class MovingFrame(MovingCameraScene):
    """A camera frame a dt updater moves, its plain values changed by a dt
    updater too, at ticks no frame reads.
    """

    def construct(self):
        clock = ValueTracker(0)
        clock.add_updater(lambda m, dt: m.increment_value(dt))
        frame = self.camera.frame
        frame.add_updater(lambda m, dt: m.shift(dt * 0.5 * RIGHT))
        camera = self.camera

        def tint(m, dt):
            m.shift(dt * 0.1 * UP)
            camera.background_opacity = 1.0 if clock.get_value() < 0.5 else 0.5

        dot = Dot(radius=0.2)
        dot.add_updater(tint)
        self.add(clock, dot, Square(side_length=1).shift(RIGHT))
        self.wait(1)


def _ticked(scene) -> list:
    plays = [p for p in scene.timeline.ensure_record().plays if p.route == "ticked"]
    assert plays
    return plays


def _record(scene) -> list[tuple]:
    """What the record keeps of each play, as levers on and off compare it:
    its route and kept captures, its tick counts, and its plans (where each
    governs from, its reason to tick everything, its structure's length).
    """
    return [
        (
            play.route,
            play.full_ticks,
            play.stepping_ticks,
            tuple(
                (t, plan.unbounded, plan.applied, len(plan.structure))
                for t, plan in play.tick_plans
            ),
            play.sample_keys(),
        )
        for play in scene.timeline.ensure_record().plays
    ]


def _same_with_levers_off(scene_class, fps: int) -> object:
    on_scene, on = render(scene_class, fps)
    off_scene, off = render(scene_class, fps, speed_levers=False)
    assert len(on) == len(off)
    for k, (a, b) in enumerate(zip(on, off, strict=True)):
        assert np.array_equal(a, b), (scene_class.__name__, fps, k)
    assert _record(on_scene) == _record(off_scene)
    return on_scene


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.setattr(ticking, "CHECKS", True)


@pytest.fixture
def unchecked(monkeypatch):
    """The check mode off, whatever the environment says: the checks do the
    work these tests count.
    """
    monkeypatch.setattr(ticking, "CHECKS", False)


# The stepping plan, reused while its structure holds


@pytest.mark.parametrize("fps", [4, 15])
def test_a_restless_play_steps_the_same_with_the_levers_on_and_off(fps, checks):
    scene = _same_with_levers_off(Restless, fps)
    plays = _ticked(scene)
    assert all(p.stepping_ticks > 0 for p in plays)
    # The structure changed at stepping ticks and at frames: plans were made
    # again, and every reuse was checked.
    assert sum(len(p.tick_plans) for p in plays) > 2 * len(plays)


def _reads(monkeypatch) -> list[str]:
    """Each reading of the structure: a walk of the whole tree."""
    reads: list[str] = []
    current = ticking.current_structure
    built = ticking.Structure.__init__

    def counted(*args, **kwargs):
        reads.append("current_structure")
        return current(*args, **kwargs)

    def counted_init(self, *args, **kwargs):
        reads.append("Structure")
        built(self, *args, **kwargs)

    monkeypatch.setattr(ticking, "current_structure", counted)
    monkeypatch.setattr(recorder, "current_structure", counted)
    monkeypatch.setattr(ticking.Structure, "__init__", counted_init)
    return reads


@pytest.mark.parametrize("levers", [True, False])
def test_the_structure_is_read_again_only_when_it_changed(
    monkeypatch, unchecked, levers
):
    """With the levers on, a play reads the structure as it plans at its
    start, once more at its first stepping tick, and once for each plan it
    makes again; off, at every stepping tick and twice for each plan made
    again.
    """
    reads = _reads(monkeypatch)
    scene, _ = render(Restless, 15, speed_levers=levers)
    plays = _ticked(scene)
    replans = sum(len(p.tick_plans) - 1 for p in plays)
    stepping = sum(p.stepping_ticks for p in plays)
    assert replans > 0
    if levers:
        assert len(reads) == 2 * len(plays) + replans
        assert len(reads) < stepping
    else:
        assert reads.count("Structure") == 0
        assert len(reads) == len(plays) + stepping + replans


def test_a_structure_that_holds_reads_the_key_it_was_read_with():
    scene = Restless()
    group = VGroup(Dot(), Dot())
    scene.add(group, Dot())
    structure = ticking.Structure(scene, [])
    assert structure.key == ticking.current_structure(scene, [])
    assert structure.holds(scene, [])
    # A list edited in place, rebound to an equal list, rebound to another.
    group.submobjects.append(Dot())
    assert not structure.holds(scene, [])
    group.submobjects.pop()
    group.submobjects = list(group.submobjects)
    assert structure.holds(scene, [])
    group.submobjects[0] = Dot()
    assert not structure.holds(scene, [])


def test_a_reused_plan_the_scene_changed_under_fails_the_check(monkeypatch, checks):
    """A structure that claims to hold while the scene changed: the check
    finds the reused plan is not the one made afresh.
    """
    monkeypatch.setattr(ticking.Structure, "holds", lambda self, scene, a: True)
    with pytest.raises(AssertionError, match="reused stepping plan"):
        render(Restless, 15)


# The camera's inputs, observed only where a frame reads them


def _observations(monkeypatch) -> list[tuple[bool, int]]:
    """For each sample of a play: whether the record kept it, and how many
    times the camera's inputs were observed in it.
    """
    seen: list[tuple[bool, int]] = []
    calls = [0]
    observe = CameraExtras.observe.__func__
    sample = PlayRun.sample

    def counted(cls, *args, **kwargs):
        calls[0] += 1
        return observe(cls, *args, **kwargs)

    def watched(self, instant, *, until, keep=False):
        before, kept = calls[0], len(self.play.samples)
        sample(self, instant, until=until, keep=keep)
        seen.append((len(self.play.samples) > kept, calls[0] - before))

    monkeypatch.setattr(CameraExtras, "observe", classmethod(counted))
    monkeypatch.setattr(PlayRun, "sample", watched)
    return seen


@pytest.mark.parametrize("levers", [True, False])
def test_the_camera_is_observed_only_at_the_samples_the_record_keeps(
    monkeypatch, unchecked, levers
):
    seen = _observations(monkeypatch)
    render(MovingFrame, 4, speed_levers=levers)
    unkept = [n for kept, n in seen if not kept]
    assert unkept
    assert all(n == 1 for kept, n in seen if kept)
    assert unkept == [0 if levers else 1] * len(unkept)


@pytest.mark.parametrize("fps", [4, 15])
def test_a_moving_camera_draws_the_same_with_the_levers_on_and_off(fps, checks):
    _same_with_levers_off(MovingFrame, fps)


def test_a_centre_function_is_called_at_every_tick_with_the_levers_on(
    monkeypatch, unchecked
):
    """Observing the camera calls the scene's centre function: every tick
    observes it, kept or not, as with the levers off.
    """
    seen = _observations(monkeypatch)
    _same_with_levers_off(camera_scenes.StatefulCentre, 4)
    assert [n for kept, n in seen if not kept]
    assert all(n == 1 for _, n in seen)


def test_an_observation_that_reads_the_one_before_fails_the_check(monkeypatch, checks):
    """Inputs that would depend on the observations before them: skipping
    some changes the inputs a frame keeps, and the check says so.
    """
    values = draw._camera_values

    def accumulated(camera, previous):
        found = values(camera, None)
        return found if previous is None else (*previous, *found)

    monkeypatch.setattr(draw, "_camera_values", accumulated)
    with pytest.raises(AssertionError, match="camera's inputs"):
        render(MovingFrame, 4)


def test_only_the_play_s_own_samples_read_its_observation():
    """The readers of a play's observation of the camera (``PlayRun._extras``),
    by the function reading it: the next observation, which shares what is
    unchanged with it, and the capture of a kept sample, both in
    :meth:`.PlayRun.sample`, with the check of a frame after skipped ticks.
    Nothing else in the engine loads it, so one made at a tick no frame
    reads is read by nothing but the next observation.
    """
    root = Path(arachne.__file__).parent
    loads: set[tuple[str, str]] = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.Attribute)
                    and inner.attr == "_extras"
                    and isinstance(inner.ctx, ast.Load)
                ):
                    loads.add((path.relative_to(root).as_posix(), node.name))
    assert sorted(loads) == [
        # Another class's attribute of the same name: a lint's memo of the
        # inputs a capture holds.
        ("lint/leaf_memo.py", "viewing"),
        ("timeline/recorder.py", "sample"),
    ]
