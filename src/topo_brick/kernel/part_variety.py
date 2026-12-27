"""
Surface part-variety and part-colour options shared by the sculpted realization stages.

`surface_part_variety`
  - `"reward_variety"` (default): the original scoring. A mold that is not used yet earns a bonus and
    each further use costs a little, so a surface tends to show many different part types.
  - `"prefer_repetition"`: the same terms with the sign reversed, on visible faces only. A mold that is
    already in the build earns the bonus and each further use adds a little. Hidden parts are scored
    neutrally. The terms only break near ties, so most models keep the same number of part types and a
    single one can even end up with more.

`part_color_mode`
  - `"mean"` (default): each part takes the palette colour nearest to its mean sampled colour.
  - `"majority"`: each part takes the palette colour that most of its samples are nearest to.

Both options change only ranking between candidates that already passed every geometric, port,
inventory and equilibrium check.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import numpy as np

SURFACE_PART_VARIETY_MODES = ("reward_variety", "prefer_repetition")
PART_COLOR_MODES = ("mean", "majority")


def validate_surface_part_variety(mode: str) -> str:
    """Return `mode` unchanged, or raise `ValueError` for an unknown value."""
    if mode not in SURFACE_PART_VARIETY_MODES:
        raise ValueError(f"surface_part_variety must be one of {SURFACE_PART_VARIETY_MODES}, got {mode!r}.")
    return mode


def validate_part_color_mode(mode: str) -> str:
    """Return `mode` unchanged, or raise `ValueError` for an unknown value."""
    if mode not in PART_COLOR_MODES:
        raise ValueError(f"part_color_mode must be one of {PART_COLOR_MODES}, got {mode!r}.")
    return mode


class RepetitionPreference:
    """Reversed first-use bonus and repeat penalty for candidates on visible faces."""

    def __init__(self, solid_occ_5x5x6: np.ndarray) -> None:
        self._solid = np.asarray(solid_occ_5x5x6, dtype=bool)

    def is_visible(self, world_boxes: Iterable[Any]) -> bool:
        """
        True when a side or top face of any box borders a cell outside the solid target. Cavities of a
        hollow shell belong to the solid target, so parts that only face a cavity are hidden.
        """
        gx, gy, gz = self._solid.shape
        for b in world_boxes:
            x0, x1 = int(math.floor(b.xmin / 5.0)), int(math.ceil(b.xmax / 5.0))
            y0, y1 = int(math.floor(b.ymin / 5.0)), int(math.ceil(b.ymax / 5.0))
            z0, z1 = int(math.floor(b.zmin / 6.0)), int(math.ceil(b.zmax / 6.0))
            if x0 <= 0 or y0 <= 0 or x1 >= gx or y1 >= gy or z1 >= gz:
                return True
            zs = slice(max(0, z0), z1)
            if not (
                self._solid[x0 - 1, y0:y1, zs].all()
                and self._solid[x1, y0:y1, zs].all()
                and self._solid[x0:x1, y0 - 1, zs].all()
                and self._solid[x0:x1, y1, zs].all()
                and self._solid[x0:x1, y0:y1, z1].all()
            ):
                return True
        return False

    def score(self, used: int, first_use: float, per_repeat: float, cap: int, visible: bool) -> float:
        """Reversed counterpart of `(first_use if used == 0 else 0) - per_repeat * min(cap, used)`."""
        if not visible or used <= 0:
            return 0.0
        return first_use + per_repeat * float(min(cap, used))


def make_repetition_preference(mode: str, prep: Any) -> Optional[RepetitionPreference]:
    """`None` in the default mode, so the original scoring code runs unchanged."""
    if validate_surface_part_variety(mode) == "reward_variety":
        return None
    solid: Optional[np.ndarray] = getattr(prep, "solid_occ6_ref", None)
    return RepetitionPreference(solid if solid is not None else prep.occ6)
