"""
Corrected data for window glass, panes, doors, their frames and two panels (certificate schema `1.2.0`).

The hand-written boxes and ports of these parts did not match the official LDraw `.dat` geometry:

  - `60601`, `60602` (glass): the export frame is right (the glass shares the origin of the `60592` /
    `60593` frame and its pegs line up with the holes of the frame at LDraw `z = -5`), but the box sat
    at `X = -2..2` while the glass is at `X = 3..7`, and the port faced the wrong way: the glass only
    joined the frame when turned by 180 degrees, which puts it on the side without holes.
  - `60607`, `60608` (hinged panes): the export frame was turned by 90 degrees, and the port was a bar at
    the middle of the pane although these parts turn on a vertical hinge along their edge.
  - `60598` (2x4x3 frame): had no hinge seats. Its `.dat` header gives them: "Place door/window at
    +/-32 4 -15". The compiled `60594` frame already has the matching seats at `(+/-32, 5, -34)`.
  - `60621`, `60623` (doors) with `60596`, `60599` (door frames): the door hung on a bar in the middle of
    the opening, 5 LDU out of plane and 4 LDU too low. The hinge holes of the frames are at LDraw
    `(+/-32, 0..140, 5)` and `(+/-32, 0..140, -15)`, and the hinge pins of the doors at `(0, 2..138, 0)`.
  - `60596`, `60598`, `60599` (frames): had a clip in the middle of the opening, where the part has no
    plastic, so glass could be certified hanging in the air. The hinge seats replace it. All top studs of
    these frames are real: the outer ones have a notch for the hinge pin and are drawn inline in the
    `.dat` files instead of through a stud subfile.
  - `15207`, `4865b` (panels 1x4x1 and 1x2x1): had top studs, but the `.dat` files draw nothing above
    the thin wall, so a model could be certified as held by a stud that does not exist.

A window pane turns on pins at both ends of its edge, and a door frame has holes only at the ends of its
opening. The seat of a door is therefore the lower pin, and the seat of a window pane the middle of its
edge: a short pane does not fit into the seat of a door frame.

Certificates written with the old data stay valid: the old records are kept in
`LEGACY_PART_PRIMITIVES`, `compute_catalog_sha256` still hashes them for schemas up to `1.1.1`, and the
independent verifier replays such certificates inside `legacy_part_data()`.

`legacy_part_data()` acts through a context variable. `asyncio.to_thread` copies it, but a worker of a
`ThreadPoolExecutor` starts without it: enter `legacy_part_data()` inside the worker. An `AssemblyState`
looks up its parts by id, so keep using it in the context in which it was built.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache, wraps
from typing import Any, Callable, Dict, FrozenSet, Iterator, Mapping, Tuple, TypeVar

from topo_brick.interface.ldu_frames import LDUBox, LDUFrame

LEGACY_PART_DATA_SCHEMAS: Tuple[str, ...] = ("1.0.0", "1.1.0", "1.1.1")
CORRECTED_PART_DATA_SCHEMA: str = "1.2.0"
CORRECTED_PART_IDS: FrozenSet[str] = frozenset(
    {"15207", "4865b", "60596", "60598", "60599", "60601", "60602", "60607", "60608", "60621", "60623"}
)

LEGACY_PART_DATA_ACTIVE: ContextVar[bool] = ContextVar("topo_brick_legacy_part_data", default=False)

# LDraw `(x, y, z)` -> `(-x, y, -z)`: the pane is thin along X and reaches from its hinge toward +Y
_PANE_EXPORT_ROT = ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
_PANE_EXPORT_POS = (0.0, -60.0, 0.0)
_DOOR_EXPORT_POS = (0.0, -137.0, 0.0)

# Hinge plane `x` and height `z` of the seats in the kernel frame of each frame: the middle of the pane in
# the window frame `60598`, the lower hinge hole in the door frames `60596` and `60599`
_HINGE_SEATS = {"60596": (-5, 7), "60598": (25, 38), "60599": (25, 7)}

_F = TypeVar("_F", bound=Callable[..., Any])


def part_data_lru_cache(maxsize: int) -> Callable[[_F], _F]:
    """`lru_cache` for functions that read part records: one separate cache for the uncorrected records."""

    def decorate(fn: _F) -> _F:
        caches = (lru_cache(maxsize=maxsize)(fn), lru_cache(maxsize=maxsize)(fn))
        active = LEGACY_PART_DATA_ACTIVE.get

        @wraps(fn)
        def cached(*args: Any, **kwargs: Any) -> Any:
            return caches[active()](*args, **kwargs)

        def cache_clear() -> None:
            for cache in caches:
                cache.cache_clear()

        cached.cache_clear = cache_clear  # type: ignore[attr-defined]
        cached.cache_info = lambda: caches[active()].cache_info()  # type: ignore[attr-defined]
        return cached  # type: ignore[return-value]

    return decorate


@contextmanager
def legacy_part_data(active: bool = True) -> Iterator[None]:
    """Make `get_brick_primitive` return the uncorrected records in this context."""
    token = LEGACY_PART_DATA_ACTIVE.set(bool(active))
    try:
        yield
    finally:
        LEGACY_PART_DATA_ACTIVE.reset(token)


def build_corrected_primitives(legacy: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the corrected records of `CORRECTED_PART_IDS`, derived from the `legacy` records."""
    from topo_brick.interface.brick_catalog import ROT_Z_TO_NEG_X, ConnectorType, PortPolarity, PortSpec

    out: Dict[str, Any] = {}
    for pid, zmax in (("60601", 44), ("60602", 68)):
        port = legacy[pid].ports[0]
        out[pid] = replace(
            legacy[pid],
            hull_boxes=(LDUBox(3, -6, 7, 7, 26, zmax),),
            ports=(replace(port, local_frame=LDUFrame(ROT_Z_TO_NEG_X, port.local_frame.pos)),),
        )
    for pid in ("60607", "60608"):
        out[pid] = replace(
            legacy[pid],
            hull_boxes=(LDUBox(-4, -4, 0, 4, 31, 60),),
            ports=(PortSpec(0, LDUFrame(0, (0, 0, 30)), PortPolarity.STUD, ConnectorType.HINGE_PIN),),
            ldraw_export_rot_ld=_PANE_EXPORT_ROT,
            ldraw_export_pos_ld=_PANE_EXPORT_POS,
        )
    for pid in ("60621", "60623"):
        out[pid] = replace(
            legacy[pid],
            hull_boxes=(LDUBox(-2, -4, 0, 2, 67, 133),),
            ports=(PortSpec(0, LDUFrame(0, (0, 0, 0)), PortPolarity.STUD, ConnectorType.HINGE_PIN),),
            ldraw_export_pos_ld=_DOOR_EXPORT_POS,
        )
    for pid, (x, z) in _HINGE_SEATS.items():
        # The clip is the last port, so every real port keeps its id (a port id is the index in `ports`)
        ports = [p for p in legacy[pid].ports if p.connector_type != ConnectorType.CLIP_3_18MM]
        for y in (-2, 62):
            ports.append(
                PortSpec(len(ports), LDUFrame(0, (x, y, z)), PortPolarity.ANTI_STUD, ConnectorType.HINGE_SOCKET)
            )
        out[pid] = replace(legacy[pid], ports=tuple(ports))
    for pid in ("15207", "4865b"):
        out[pid] = replace(
            legacy[pid], ports=tuple(p for p in legacy[pid].ports if p.polarity == PortPolarity.ANTI_STUD)
        )
    return out
