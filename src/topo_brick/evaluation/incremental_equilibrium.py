"""
Incremental primal witness for prefix equilibrium under `TABLE_FRICTION_ONLY`.

Placing one part adds six Newton-Euler rows and the columns of that part's own contact patches to the
prefix LP; every earlier row, column and capacity is unchanged. `IncrementalPrefixWitness` therefore
keeps one explicit solution of the prefix LP and, for each new part, re-solves only a small region
(the part, what it touches, and a load path to the table) with the wrenches of all other patches
frozen on the right-hand side.

Why the complete LP would accept an accepted extension too: rows of region parts are solved by the same
`_solve_subassembly_component` builder, against the frozen wrenches, and residual-checked; rows of all
other parts contain no changed column. The combined vector is a feasible point of the complete prefix
LP with `eta <= ACCEPT_ETA < 1`, so the LP optimum is also below one. The witness never rejects a
prefix: `try_extend` returns `None` when it finds no such point and the caller solves the full LP.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from topo_brick.evaluation.static_equilibrium import (
    EquilibriumResult,
    FoundationPolicy,
    PatchWrenches,
    PrimalEquilibriumWitness,
    SparseStaticEquilibriumValidator,
)
from topo_brick.interface.brick_catalog import get_brick_primitive
from topo_brick.interface.port_manifold import AssemblyState

PairKey = Tuple[int, int]


class IncrementalPrefixWitness:
    """One explicit primal solution of the prefix LP, extended part by part."""

    ACCEPT_ETA: float = 0.98
    ACCEPT_RESIDUAL: float = 9e-6
    MAX_PENDING: int = 512
    CHUNK: int = 8
    WIDEN_RINGS: Tuple[int, ...] = (0, 1, 3)

    def __init__(self, validator: SparseStaticEquilibriumValidator, ground_plane_z_ldu: float) -> None:
        self.validator = validator
        self.ground_z = float(ground_plane_z_ldu)
        self.reset(None)

    def reset(self, state: Optional[AssemblyState]) -> None:
        """Forget the solution; re-register every part of `state` (needed after a part is removed)."""
        self._contacts: Dict[PairKey, List[Any]] = {}
        self._keys_of: Dict[int, List[PairKey]] = {}
        self._nbrs: Dict[int, Set[int]] = {}
        self._hop: Dict[int, int] = {}
        self._com_xy: Dict[int, Tuple[float, float]] = {}
        self._off_table = False
        self._pending: List[int] = []
        self._wrenches: PatchWrenches = {}
        self._net_loads: Dict[PairKey, Tuple[float, float, float, float, float, float]] = {}
        self._eta = 0.0
        self._residuals = (0.0, 0.0)
        self.has_base = False
        if state is not None:
            for iid in list(state.placed_parts):
                self.observe(state, iid)

    @property
    def needs_base(self) -> bool:
        """True when `try_extend` cannot start until the next `adopt`."""
        return not self.has_base or len(self._pending) > self.MAX_PENDING

    def observe(self, state: AssemblyState, iid: int) -> None:
        """Register one placed part and its contacts with the parts registered before it."""
        placed = state._parts[iid]
        self._keys_of[iid] = []
        self._nbrs[iid] = set()
        tot_v = max(sum(float(b.volume_ldu3) for b in placed.world_boxes), 1.0)
        self._com_xy[iid] = (
            sum(0.5 * (b.xmin + b.xmax) * float(b.volume_ldu3) for b in placed.world_boxes) / tot_v,
            sum(0.5 * (b.ymin + b.ymax) * float(b.volume_ldu3) for b in placed.world_boxes) / tot_v,
        )
        if placed.is_grounded:
            if abs(float(min(b.zmin for b in placed.world_boxes)) - self.ground_z) > 0.25:
                self._off_table = True
            for row in self.validator._table_contacts(iid, placed):
                key = (row[1][0], iid)
                self._contacts[key] = [row]
                self._keys_of[iid].append(key)
        for port in get_brick_primitive(placed.part_id).ports:
            gpid = (iid, port.port_id)
            other = state._matched_ports.get(gpid)
            if other is None or other[0] not in self._keys_of or other[0] == iid:
                continue
            edge = (gpid, other) if gpid < other else (other, gpid)
            key = (edge[0][0], edge[1][0])
            if key not in self._contacts:
                self._contacts[key] = []
                self._keys_of[key[0]].append(key)
                self._keys_of[key[1]].append(key)
                self._nbrs[key[0]].add(key[1])
                self._nbrs[key[1]].add(key[0])
            self._contacts[key].append(self.validator._port_contact(state._parts, edge))
        best = (
            0
            if placed.is_grounded
            else min((self._hop[nb] + 1 for nb in self._nbrs[iid] if nb in self._hop), default=-1)
        )
        if best >= 0:
            self._hop[iid] = best
            queue = [iid]
            while queue:
                nxt: List[int] = []
                for cur in queue:
                    for nb in self._nbrs[cur]:
                        if self._hop.get(nb, 1 << 30) > self._hop[cur] + 1:
                            self._hop[nb] = self._hop[cur] + 1
                            nxt.append(nb)
                queue = nxt
        self._pending.append(iid)

    def adopt(self, wrenches: PatchWrenches, result: EquilibriumResult) -> None:
        """Take over the solution of a stable full LP solve of the current prefix."""
        witness = result.primal_witness
        if not result.is_stable or witness is None or not wrenches:
            return
        self._wrenches = wrenches
        self._net_loads = dict(witness.patch_net_loads)
        self._eta = float(witness.eta_value)
        self._residuals = (float(witness.max_eq_residual_g), float(witness.max_ub_violation))
        self._pending = []
        self.has_base = True

    def try_extend(
        self, state: AssemblyState, deadline_monotonic_s: Optional[float] = None
    ) -> Optional[PrimalEquilibriumWitness]:
        """Extend the solution over all pending parts, or return `None` (which says nothing about the prefix)."""
        if self.needs_base or self._off_table or len(self._hop) < len(self._keys_of):
            return None
        while self._pending:
            chunk = self._pending[: self.CHUNK]
            later = set(self._pending[self.CHUNK :])
            allowed = {iid for iid in self._keys_of if iid not in later} if later else set(self._keys_of)
            prev_region: Optional[Set[int]] = None
            for rings in self.WIDEN_RINGS:
                region = self._region(chunk, allowed, rings)
                if region is None:
                    return None
                if region == prev_region:
                    continue
                prev_region = region
                if self._solve_region(state, region, deadline_monotonic_s):
                    break
            else:
                return None
            self._pending = self._pending[self.CHUNK :]
        if self._eta > self.ACCEPT_ETA:
            return None
        self.validator.witness_reuse_hits += 1
        return PrimalEquilibriumWitness(
            max_eq_residual_g=self._residuals[0],
            max_ub_violation=self._residuals[1],
            eta_value=self._eta,
            num_variables=0,
            num_equality_rows=6 * len(self._keys_of),
            num_inequality_rows=0,
            patch_net_loads=dict(self._net_loads),
        )

    def _region(self, chunk: Sequence[int], allowed: Set[int], rings: int) -> Optional[Set[int]]:
        """New parts, their neighbours, and shortest load paths to the table, grown by `rings`."""
        region = set(chunk)
        starts = list(chunk)
        for iid in chunk:
            touching = [nb for nb in self._nbrs[iid] if nb in allowed]
            region.update(touching)
            if rings > 0:
                starts.extend(sorted(touching))
        for start in starts:
            cur = start
            while self._hop[cur] > 0:
                cx, cy = self._com_xy[cur]
                down = [nb for nb in self._nbrs[cur] if nb in allowed and self._hop[nb] < self._hop[cur]]
                if not down:
                    return None
                cur = min(
                    down,
                    key=lambda nb: (
                        nb not in region,
                        (self._com_xy[nb][0] - cx) ** 2 + (self._com_xy[nb][1] - cy) ** 2,
                        nb,
                    ),
                )
                region.add(cur)
        for _ in range(rings):
            region |= {nb for iid in region for nb in self._nbrs[iid] if nb in allowed}
        return region

    def _solve_region(
        self, state: AssemblyState, region: Set[int], deadline_monotonic_s: Optional[float]
    ) -> bool:
        keys = {
            k for iid in region for k in self._keys_of[iid] if k[0] < 0 or (k[0] in region and k[1] in region)
        }
        applied: Dict[int, Tuple[float, ...]] = {}
        for iid in region:
            frozen = [
                self._wrenches[k][iid] for k in self._keys_of[iid] if k not in keys and k in self._wrenches
            ]
            if frozen:
                applied[iid] = tuple(np.sum(np.asarray(frozen, dtype=np.float64), axis=0))
        sink: PatchWrenches = {}
        ok, eta, _, _, _, _, witness = self.validator._solve_subassembly_component(
            state._parts,
            sorted(region),
            [row for k in sorted(keys) for row in self._contacts[k]],
            deadline_monotonic_s=deadline_monotonic_s,
            applied_wrenches=applied,
            wrench_sink=sink,
        )
        if (
            not ok
            or witness is None
            or eta > self.ACCEPT_ETA
            or witness.max_eq_residual_g > self.ACCEPT_RESIDUAL
            or witness.max_ub_violation > self.ACCEPT_RESIDUAL
        ):
            return False
        self._wrenches.update(sink)
        self._net_loads.update(witness.patch_net_loads)
        self._eta = max(self._eta, float(eta))
        self._residuals = (
            max(self._residuals[0], float(witness.max_eq_residual_g)),
            max(self._residuals[1], float(witness.max_ub_violation)),
        )
        return True


def make_prefix_witness(
    validator: Any, foundation_policy: FoundationPolicy, n_steps: int, ground_plane_z_ldu: float
) -> Optional[IncrementalPrefixWitness]:
    """Incremental witness for long table-friction traces; `None` keeps the full-LP prefix check."""
    if (
        foundation_policy != FoundationPolicy.TABLE_FRICTION_ONLY
        or n_steps < 48
        or not isinstance(validator, SparseStaticEquilibriumValidator)
    ):
        return None
    return IncrementalPrefixWitness(validator, ground_plane_z_ldu)
