from __future__ import annotations

import itertools as it
from collections.abc import Iterable

from ..mobject.mobject import Mobject
from ..mobject.three_d._mesh import core_only
from ..utils.iterables import remove_list_redundancies

__all__ = ["extract_mobject_family_members"]


def _drawn_members(mob: Mobject) -> list[Mobject]:
    """``mob``'s family members with points, and those only the core draws,
    which may have none.
    """
    return [m for m in mob.get_family() if m.get_num_points() > 0 or core_only(m)]


def extract_mobject_family_members(
    mobjects: Iterable[Mobject],
    use_z_index: bool = False,
    only_those_with_points: bool = False,
) -> list[Mobject]:
    """Returns a list of the types of mobjects and their family members present.
    A "family" in this context refers to a mobject, its submobjects, and their
    submobjects, recursively.

    Parameters
    ----------
    mobjects
        The Mobjects currently in the Scene
    only_those_with_points
        Whether or not to only do this for
        those mobjects that have points. By default False. An object only
        the core draws is kept with no points too, so that whatever draws
        the frame meets it and refuses it (``render.core_only``) rather
        than draw nothing in its place.

    Returns
    -------
    list
        list of the mobjects and family members.
    """
    method = _drawn_members if only_those_with_points else Mobject.get_family
    extracted_mobjects = remove_list_redundancies(
        list(it.chain(*(method(m) for m in mobjects))),
    )
    if use_z_index:
        return sorted(extracted_mobjects, key=lambda m: m.z_index)
    return extracted_mobjects
