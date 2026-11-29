"""Scenes that load a model fixture, for the tests of what loading one
reports.
"""

from __future__ import annotations

from arachne import Scene
from arachne.assets import load_asset


class LoadsAShinyModel(Scene):
    """Loads a model carrying material data the engine does not draw."""

    def construct(self):
        load_asset("fixture:shiny-box")
        self.wait(0.5)


class LoadsAPlainModel(Scene):
    """Loads a model carrying nothing the engine leaves undrawn."""

    def construct(self):
        load_asset("fixture:nested-box")
        self.wait(0.5)
