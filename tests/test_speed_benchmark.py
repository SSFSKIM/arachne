"""The speed benchmark's pure pieces (``benchmarks/speed/run.py``): its frame
schedule, its edit of a scene's source, and how it aggregates runs. No scene
is run.
"""

from __future__ import annotations

import ast
import configparser
import importlib.util
import os
import statistics
import sys
from fractions import Fraction
from pathlib import Path

import pytest

SPEED = Path(__file__).resolve().parents[1] / "benchmarks" / "speed"


def _load():
    spec = importlib.util.spec_from_file_location("speed_run", SPEED / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


run = _load()


# The schedule


def test_schedule_is_inside_the_span_on_the_tick_and_never_sampled():
    duration = Fraction(7, 2)
    sampled = {Fraction(k, 15) for k in range(0, 53)}
    found = run.frame_schedule(duration, sampled)
    assert len(found) == 5
    assert found == sorted(found)
    assert len(set(found)) == 5
    for t in found:
        assert 0 < t < duration
        assert (t * 60).denominator == 1
        assert t not in sampled


def test_schedule_is_seeded():
    duration, sampled = Fraction(60), {Fraction(k, 15) for k in range(900)}
    assert run.frame_schedule(duration, sampled) == run.frame_schedule(
        duration, sampled
    )
    assert run.frame_schedule(duration, sampled, seed=1) != run.frame_schedule(
        duration, sampled
    )


def test_schedule_takes_every_free_instant_when_fewer_than_five():
    duration = Fraction(1, 10)  # ticks 1/60 .. 5/60 inside it
    sampled = {Fraction(1, 60), Fraction(3, 60)}
    assert run.frame_schedule(duration, sampled) == [
        Fraction(2, 60),
        Fraction(4, 60),
        Fraction(5, 60),
    ]
    assert run.frame_schedule(Fraction(1, 60), ()) == []


def test_schedule_never_reaches_a_duration_off_the_tick():
    duration = Fraction(1, 7)  # 8.57 ticks
    found = run.frame_schedule(duration, (), n=100)
    assert found == [Fraction(k, 60) for k in range(1, 9)]


# The edit

SOURCE = """\
from arachne import *


class Other(Scene):
    def construct(self):
        self.play(Wait(), run_time=4)


class Edited(Scene):
    def construct(self):
        self.play(FadeIn(Dot()), run_time=1)
        self.wait(2)
        self.play(
            FadeOut(Dot()),
            run_time=1.5 * 2,
        )
        self.wait(1)


class Bare(Scene):
    def construct(self):
        self.play(FadeIn(Dot()), run_time=1)
        self.play(FadeOut(Dot()))
"""


def test_the_edit_lengthens_only_the_last_play():
    edited = run.edit_last_run_time(SOURCE, "Edited")
    ast.parse(edited)
    before, after = SOURCE.splitlines(), edited.splitlines()
    changed = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    assert changed == [
        ("            run_time=1.5 * 2,", "            run_time=(1.5 * 2) + 0.5,")
    ]


def test_the_edit_reads_columns_past_non_ascii_text():
    source = (
        "class S:\n"
        "    def construct(self):\n"
        '        self.play(Write(Text("é → ∞")), run_time=2)\n'
    )
    edited = run.edit_last_run_time(source, "S")
    assert edited.splitlines()[2] == (
        '        self.play(Write(Text("é → ∞")), run_time=(2) + 0.5)'
    )


def test_the_edit_refuses_a_last_play_without_run_time():
    with pytest.raises(run.EditRefused, match=r"last play of Bare\.construct"):
        run.edit_last_run_time(SOURCE, "Bare")


def test_the_edit_refuses_a_scene_it_cannot_find():
    with pytest.raises(run.EditRefused, match="no class 'Missing'"):
        run.edit_last_run_time(SOURCE, "Missing")


def test_every_benchmark_scene_takes_the_edit():
    source = (SPEED / "scenes.py").read_text()
    for scene in run.SCENES:
        edited = run.edit_last_run_time(source, scene)
        assert edited != source
        ast.parse(edited)


# The aggregation


def _session_row(frames, open_s, reload_s, lint_s, routes):
    return {
        "frames_s": frames,
        "open_s": open_s,
        "frame0_s": 0.1,
        "write_s": 0.0,
        "reload_s": reload_s,
        "lint_s": lint_s,
        "floor_s": reload_s + lint_s,
        "duration_s": 60.0,
        "plays": 10,
        "samples": 100,
        "record_json_bytes": 1000,
        "rss_before_open_mib": 100.0,
        "rss_after_open_mib": 200.0,
        "vmhwm_mib": None,
        "maxrss_mib": 210.0,
        "forward_runs": 0,
        "lint_forward_runs": 0,
        "routes": routes,
        "schedule": ["1/60"],
    }


def test_session_aggregation_is_medians_of_run_medians():
    routes = {"trusted": 8, "ticked": 2}
    rows = [
        _session_row([0, 0, 0, 10, 10], 3.0, 1.0, 1.0, routes),
        _session_row([5, 5, 5, 6, 6], 1.0, 2.0, 3.0, routes),
        _session_row([7, 7, 7, 8, 8], 2.0, 3.0, 2.0, routes),
    ]
    found = run.aggregate_session(rows)
    assert found["frame_rep_medians_s"] == [0, 5, 7]
    assert found["frame_s"] == 5
    # Not the median of every frame pooled, which is 6.
    assert statistics.median([t for row in rows for t in row["frames_s"]]) == 6
    assert found["frame_max_s"] == 10
    assert found["open_s"] == 2.0
    # The median of the runs' floors (2, 5, 5), not the sum of the
    # components' medians (2 + 2).
    assert found["floor_s"] == 5.0
    assert found["reload_s"] + found["lint_s"] == 4.0
    assert found["vmhwm_mib"] is None
    assert found["routes"] == {"state": 0, "ticked": 2, "trusted": 8}


def test_render_aggregation_gives_speedup_against_one_worker():
    rows = [
        {"workers": w, "wall_s": s, "movie_bytes": 10, "fallback": None}
        for w, s in ((1, 10.0), (1, 12.0), (1, 11.0), (4, 4.0), (4, 5.0), (4, 3.0))
    ]
    found = run.aggregate_render(rows)
    assert found[1]["wall_s"] == 11.0
    assert found[1]["speedup"] == 1.0
    assert found[4]["wall_s"] == 4.0
    assert found[4]["speedup"] == 11.0 / 4.0
    without_one = run.aggregate_render([r for r in rows if r["workers"] == 4])
    assert without_one[4]["speedup"] is None


# What a run starts from


def test_a_run_takes_the_packaged_defaults_over_a_user_config(tmp_path):
    from arachne._config.utils import ManimConfig, config_file_paths

    user = tmp_path / "arachne.cfg"
    user.write_text(
        f"[CLI]\nspeed_levers = False\ntypeset_dir = {tmp_path}\nrender_workers = 3\n"
    )
    parser = configparser.ConfigParser()
    parser.read([config_file_paths()[0], user])
    config = ManimConfig().digest_parser(parser)
    assert not config.speed_levers
    run.packaged_defaults(config)
    defaults = configparser.ConfigParser()
    defaults.read(config_file_paths()[0])
    expected = ManimConfig().digest_parser(defaults)
    assert config.speed_levers
    assert config.typeset_dir is None
    assert config.render_workers == 1
    assert dict(config.items()) == dict(expected.items())


def test_a_run_imports_the_engine_of_its_checkout(monkeypatch):
    monkeypatch.setenv("ARACHNE_TYPESET_DIR", "/elsewhere")
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    env = run.child_env()
    assert not [k for k in env if k.startswith("ARACHNE_")]
    assert env["PYTHONPATH"].split(os.pathsep) == [str(run.CHECKOUT), "/elsewhere"]
    assert (run.CHECKOUT / "arachne" / "__init__.py").is_file()
    assert env["PYTHONHASHSEED"] == "0"


@pytest.mark.parametrize(
    "argv",
    [["--reps", "0"], ["--workers", "1,0"], ["--workers", "two"], ["--workers", ","]],
)
def test_bad_counts_are_refused(argv, capsys):
    with pytest.raises(SystemExit) as refused:
        run.main(argv)
    assert refused.value.code == 2
    assert "must be" in capsys.readouterr().err
