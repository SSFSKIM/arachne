"""A render's painters kept past its end, for a test that reads them once
the render returned.
"""

from __future__ import annotations

import pytest

from arachne.frame_ir.painter import Owner


def keep_painters(monkeypatch: pytest.MonkeyPatch) -> None:
    """While the test runs, no owner lets go of its painters
    (``painter.Owner``): a render's stay registered, as they last drew.
    """
    monkeypatch.setattr(Owner, "release", lambda self: None)
