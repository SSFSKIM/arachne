"""Drawing a scene that holds a GPU-only capability.

The seam a scene uses: :class:`LayerSpec` and :func:`set_layer` make an
object a layer of its own with effects, :func:`set_focus` gives the camera
a depth in focus (:mod:`.layer`). A session draws such a scene as a stack
(:mod:`.session`, :mod:`.stack`) on the one GPU device a process draws on
(:mod:`.device`), and so does a render, once the scene's record is
complete; :mod:`.guard` refuses a render that drew before then.

Nothing here imports the GPU build when imported: only a scene on the
``gpu`` route asks for it.
"""

from __future__ import annotations

__all__ = ["LayerSpec", "set_focus", "set_layer"]

from .layer import LayerSpec, set_focus, set_layer
