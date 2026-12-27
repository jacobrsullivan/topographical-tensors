"""
Phase 17 audit: surface part repetition, majority part colour, incremental prefix equilibrium under
`TABLE_FRICTION_ONLY`, and corrected window glass / hinged pane data.
"""

from __future__ import annotations

import copy
import json
import time
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest

import topo_brick as tb
from topo_brick.evaluation import independent_verifier as iv
from topo_brick.evaluation import physical_validation, static_equilibrium
from topo_brick.evaluation.incremental_equilibrium import IncrementalPrefixWitness
from topo_brick.evaluation.static_equilibrium import SparseStaticEquilibriumValidator
from topo_brick.interface import port_manifold
from topo_brick.interface.brick_catalog import LEGACY_PART_PRIMITIVES, ConnectorType, get_brick_primitive
from topo_brick.interface.ldu_frames import C4_Z_ROT_IDS, LDUBox, LDUFrame
from topo_brick.interface.part_data_corrections import CORRECTED_PART_IDS, legacy_part_data
from topo_brick.interface.port_manifold import AssemblyState
from topo_brick.interface.release_provenance import PINNED_RELEASE_CATALOG_SHA256_BY_SCHEMA
from topo_brick.interface.se3_kinematics import ContinuousSE3Pose, _topo_brick_se3_to_ldraw_line
from topo_brick.kernel.kernel_contracts import AtomicBuildStep, AtomicOpType, ExecutionTrace
from topo_brick.kernel.part_variety import RepetitionPreference
from topo_brick.kernel.sculpted_primitives import assign_perceptual_ldraw_colors

TABLE = "table_friction_only"
Item = Tuple[str, int, Tuple[int, int, int]]


def _check(cond: bool, msg: str = "") -> None:
    if not cond:
        raise AssertionError(msg)


def _state(items: Sequence[Item]) -> AssemblyState:
    st = AssemblyState()
    for pid, rot, pos in items:
        frame = LDUFrame(rot, pos)
        zmin = min(b.transform(frame).zmin for b in get_brick_primitive(pid).hull_boxes)
        st.place_root_part(pid, frame, is_grounded=zmin <= 0)
    return st


def _tower_with_arm(courses: int, arm: int, counterweight: int = 0) -> List[Item]:
    items: List[Item] = [("3001", 0, (0, 0, 24 * i)) for i in range(courses)]
    items += [("3001", 0, (0, 40 * (j + 1), 24 * (courses + j))) for j in range(arm)]
    items += [("3001", 0, (0, 40 * arm, 24 * (courses + arm + j))) for j in range(counterweight)]
    return items


def _certificate(items: Sequence[Item], policy: str = TABLE) -> Tuple[Any, Dict[str, Any]]:
    kernel = tb.TopoBrickKernel()
    st = _state(items)
    certs = kernel.certify(st, foundation_policy=policy)
    art = iv.export_certificate_artifact(st, certs, validator=kernel.validator, foundation_policy=policy)
    return certs, art.to_json_dict()


def _verify(data: Dict[str, Any], **obligations: Any) -> Any:
    return iv.verify_certificate_independently(
        iv.VersionedCertificateArtifact.from_json_dict(data), iv.VerificationObligations(**obligations)
    )


def _without_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(iv._IncrementalPrefixEquilibrium, "try_extend", lambda self: None)
    monkeypatch.setattr(IncrementalPrefixWitness, "try_extend", lambda self, state, deadline=None: None)


# --- Incremental prefix equilibrium ---------------------------------------------------------------


@pytest.mark.parametrize(
    "items, stable",
    [
        (_tower_with_arm(60, 2, 12), True),
        (_tower_with_arm(56, 14), False),  # overhang grows until the tower tips
        (_tower_with_arm(50, 5, 40), False),  # weight stacked on the overhang
        (_tower_with_arm(52, 1) + [("3001", 0, (600, 0, 240))], False),  # a floating part
    ],
    ids=["stable", "tipping", "overhang", "floating"],
)
def test_p17_incremental_and_full_prefix_checks_agree(
    items: List[Item], stable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same statuses, same first unstable step and byte-identical certificate with and without the fast path."""
    fast_c, fast_d = _certificate(items)
    fast_v = _verify(fast_d)
    with monkeypatch.context() as mp:
        _without_fast_path(mp)
        full_c, full_d = _certificate(items)
        full_v = _verify(full_d)
    _check(fast_d == full_d, "certificate content changed")
    _check(fast_c.prefix_mechanics.first_unstable_step == full_c.prefix_mechanics.first_unstable_step)
    _check(fast_c.prefix_mechanics.stable_steps == full_c.prefix_mechanics.stable_steps)
    _check(fast_v.verified == full_v.verified == stable, str(fast_v.failure_reasons))
    _check(fast_v.prefix_mechanics_valid == full_v.prefix_mechanics_valid)
    _check(fast_v.failure_reasons == full_v.failure_reasons)


def test_p17_every_incremental_acceptance_is_a_solution_of_the_full_lp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each accepted prefix also passes a from-scratch LP, with an optimum no worse than the witness."""
    accepted = Counter()
    v_ext = iv._IncrementalPrefixEquilibrium.try_extend
    k_ext = IncrementalPrefixWitness.try_extend

    def v_checked(self: Any) -> Any:
        res = v_ext(self)
        if res is not None:
            accepted["verifier"] += 1
            caps = {
                "clutch_force_capacity_grams": self.clutch_f,
                "moment_arm_capacity_ldu": self.m_arm,
                "friction_coeff": self.mu,
            }
            ok, eta, _, _ = iv._independent_cubic_equilibrium_lp(
                self.parts, self.foundation_policy, caps, self.gravity_unit, ground_plane_z_ldu=self.ground_z
            )
            _check(ok and eta <= res[0] + 1e-6)
            for iid, entry in self.parts.items():
                grams = float(get_brick_primitive(str(entry["part_id"])).mass_grams)
                total = np.zeros(6)
                total[:3] = np.asarray(self.gravity_unit) * grams
                for key in self._keys_of[iid]:
                    total += np.asarray(self._wrench(key, iid))
                _check(float(np.max(np.abs(total))) <= 1e-4, f"part {iid} is not in balance")
        return res

    def k_checked(self: Any, state: Any, deadline: Any = None) -> Any:
        res = k_ext(self, state, deadline)
        if res is not None:
            accepted["kernel"] += 1
            full = self.validator.evaluate(state, foundation_policy=TABLE, ground_plane_z_ldu=self.ground_z)
            _check(full.is_stable and full.peak_utilization <= res.eta_value + 1e-6)
        return res

    monkeypatch.setattr(iv._IncrementalPrefixEquilibrium, "try_extend", v_checked)
    monkeypatch.setattr(IncrementalPrefixWitness, "try_extend", k_checked)
    rng = np.random.default_rng(7)
    items: List[Item] = [("3001", 0, (0, 0, 0)), ("3001", 0, (0, 80, 0)), ("3001", 0, (40, 0, 0))]
    st = _state(items)
    while len(items) < 75:
        _, _, pos = items[int(rng.integers(max(0, len(items) - 14), len(items)))]
        cand = (
            "3001",
            C4_Z_ROT_IDS[int(rng.integers(0, 2))],
            (pos[0] + 20 * int(rng.integers(-1, 2)), pos[1] + 20 * int(rng.integers(-1, 2)), pos[2] + 24),
        )
        try:
            st.place_root_part(cand[0], LDUFrame(cand[1], cand[2]), is_grounded=False)
        except ValueError:
            continue
        items.append(cand)
    _verify(_certificate(items)[1])
    _verify(_certificate(_tower_with_arm(60, 3, 6))[1])
    # The growing overhang is what the plumb witness of the certifier cannot carry
    _certificate(_tower_with_arm(56, 14))
    _check(accepted["verifier"] > 0 and accepted["kernel"] > 0, str(accepted))


# --- Shortcuts against the complete LP ------------------------------------------------------------


def _patch_loaded_beyond_its_studs() -> List[Item]:
    """2x8 bricks on the two end studs of a brick; the complete LP rejects step 47, a last prop helps."""
    items: List[Item] = [("3001", 0, (1000 + 100 * k, 0, 0)) for k in range(10)]
    items += [("3007", 0, (0, 0, 0)), ("3001", 0, (0, 0, 24)), ("3001", 0, (0, 60, 48))]
    items += [("3007", 0, (0, 20, 72 + 24 * k)) for k in range(39)]
    return items + [("3005", 0, (0, 120, 24))]


def _ground_brick_that_tips() -> List[Item]:
    """2x8 bricks held by one stud of a 1x1 brick on the baseplate; the prop under the far end comes last."""
    items: List[Item] = [("3001", 0, (1000 + 100 * (k % 8), 1000 + 100 * (k // 8), 0)) for k in range(32)]
    items += [("3005", 0, (0, 0, 0))] + [("3007", 0, (0, 0, 24 * (k + 1))) for k in range(18)]
    return items + [("3005", 0, (0, 140, 0))]


def test_p17_certifier_never_overrules_the_complete_lp() -> None:
    """The bearing witness used to accept steps whose complete LP had just been solved and found unstable."""
    items = _patch_loaded_beyond_its_studs()
    certs, data = _certificate(items)
    validator = tb.TopoBrickKernel().validator
    first_bad = next(
        n
        for n in range(44, len(items))
        if not validator.evaluate(_state(items[: n + 1]), foundation_policy=TABLE, _wrench_sink={}).is_stable
    )
    _check(certs.static_mechanics.is_stable, "the finished model is stable")
    _check(certs.prefix_mechanics.status.value == "FAIL")
    _check(certs.prefix_mechanics.first_unstable_step == first_bad, f"{first_bad}")
    _check(not _verify(data).verified)


def test_p17_verifier_checks_the_foundation_patch_and_heeds_its_own_lp() -> None:
    _, data = _certificate(_ground_brick_that_tips(), "clutched_baseplate")
    data["claimed_certificates"]["prefix_mechanics"] = "PASS"
    rep = _verify(data)
    _check(rep.static_mechanics_valid and not rep.prefix_mechanics_valid and not rep.verified)
    _check(rep.failure_reasons == ("prefix_equilibrium_replay_failed",), str(rep.failure_reasons))


def _random_stack(rng: np.random.Generator, n: int, up_share: float = 0.8) -> List[Item]:
    items: List[Item] = [("3003", int(rng.choice(C4_Z_ROT_IDS)), (0, 0, 0))]
    st = _state(items)
    for _ in range(40 * n):
        if len(items) >= n:
            break
        ref = list(st.placed_parts.values())[int(rng.integers(max(0, len(items) - 6), len(items)))]
        pid = str(rng.choice(["3001", "3004", "3005", "3010", "3020"]))
        rot = int(rng.choice(C4_Z_ROT_IDS))
        up = bool(rng.random() < up_share)
        height = get_brick_primitive(pid).hull_boxes[0].zmax
        z = max(b.zmax for b in ref.world_boxes) if up else min(b.zmin for b in ref.world_boxes) - height
        x, y, _ = ref.pose.pos
        pos = (x + 20 * int(rng.integers(-3, 4)), y + 20 * int(rng.integers(-3, 4)), z)
        if z < 0:
            continue
        try:
            iid = st.place_root_part(pid, LDUFrame(rot, pos), is_grounded=z == 0)
        except ValueError:
            continue
        if max(st.compute_support_depths().values()) >= 999:
            st.remove_part(iid)
            continue
        items.append((pid, rot, pos))
    return items


@pytest.mark.parametrize("policy", [TABLE, "clutched_baseplate"])
def test_p17_certifier_shortcuts_accept_only_what_the_complete_lp_accepts(policy: str) -> None:
    """Prefix order of the certifier on weak bricks: plumb extension, bearing witness, complete LP."""
    # Two cases in which the plumb extension added moments about world axes to moments about turned port axes
    fixed: List[Tuple[List[Item], float, float]] = [
        ([("3003", 10, (0, 0, 0))] + [("3001", 0, (0, 0, 24 * k)) for k in range(1, 6)], 10.0, 2.0),
        (
            [
                ("3001", 1, (0, -20, 0)),
                ("3005", 1, (200, 40, 0)),
                ("3010", 9, (220, 40, 24)),
                ("3020", 10, (240, -20, 0)),
                ("3001", 1, (280, 40, 8)),
                ("3004", 9, (260, 40, 32)),
                ("3020", 1, (300, 40, 32)),
            ],
            3.0,
            25.0,
        ),
    ]
    rng = np.random.default_rng(11)
    accepted = Counter()
    for case in range(120):
        items, clutch, crush = (
            fixed[case]
            if case < len(fixed)
            else (_random_stack(rng, 14, 0.6), float(rng.choice([1.0, 3.0, 10.0])), float(rng.choice([2.0, 25.0])))
        )
        validator = SparseStaticEquilibriumValidator(clutch_force_capacity_grams=clutch, normal_crush_ratio=crush)
        st, base, deltas, hops = AssemblyState(), None, {}, {}
        for pid, rot, pos in items:
            iid = st.place_root_part(pid, LDUFrame(rot, pos), is_grounded=pos[2] == 0)
            iid = getattr(iid, "instance_id", iid)
            full = validator.evaluate(st, foundation_policy=policy, _wrench_sink={})
            ok, _ = validator.can_extend_plumb_primal_witness(
                st, iid, deltas, base_witness=base, hop_cache=hops, foundation_policy=tb.FoundationPolicy(policy)
            )
            pier: List[Any] = []
            pier_ok, _ = validator.verify_two_pier_bearing_compression(
                st, foundation_policy=tb.FoundationPolicy(policy), out_witness=pier
            )
            for kind, claim in (("plumb" if base is None else "plumb on a solution", ok), ("bearing", pier_ok)):
                if claim:
                    accepted[kind] += 1
                    _check(full.is_stable, f"{kind} accepts eta {full.peak_utilization}: {items}")
            if not full.is_stable:
                break
            if not ok:
                base = pier[0] if pier_ok else full.primal_witness
                deltas.clear()
    _check(min(accepted[k] for k in ("plumb", "plumb on a solution", "bearing")) > 20, str(accepted))


@pytest.mark.parametrize("policy", [TABLE, "clutched_baseplate", "fixed_anchor"])
def test_p17_verifier_bearing_witness_accepts_only_what_the_complete_lp_accepts(policy: str) -> None:
    rng = np.random.default_rng(5)
    accepted = 0
    for _ in range(50):
        caps = {
            "clutch_force_capacity_grams": float(rng.choice([0.3, 1.0, 3.0])),
            "moment_arm_capacity_ldu": float(rng.choice([8.0, 40.0])),
            "friction_coeff": 0.5,
        }
        eq = iv._IncrementalPrefixEquilibrium(policy, caps, (0.0, 0.0, -1.0), 0.0)
        for iid, (pid, rot, pos) in enumerate(_random_stack(rng, 14)):
            entry = {"instance_id": iid, "part_id": pid, "rot_id": rot, "pos": list(pos), "is_grounded": pos[2] == 0}
            frame = LDUFrame(rot, pos)
            eq.observe(iid, entry, tuple(b.transform(frame) for b in get_brick_primitive(pid).hull_boxes))
            if eq.bearing_witness():
                accepted += 1
                ok, eta, _, _ = eq.full_solve()
                _check(ok and eta <= 1.0, f"{eta}")
    _check(accepted > 100, str(accepted))


def test_p17_verifier_shortcuts_need_the_contact_rows_of_the_lp() -> None:
    """A part hung on ports that do not face the same way has no patch row, so no shortcut may use it."""
    eq = iv._IncrementalPrefixEquilibrium(
        TABLE, {"clutch_force_capacity_grams": 99.9, "moment_arm_capacity_ldu": 40.0}, (0.0, 0.0, -1.0), 0.0
    )
    box = get_brick_primitive("3001").hull_boxes[0]
    for iid, z in enumerate((0, 24)):
        frame = LDUFrame(0, (0, 0, z))
        entry = {"instance_id": iid, "part_id": "3001", "rot_id": 0, "pos": [0, 0, z], "is_grounded": z == 0}
        eq.observe(iid, entry, (box.transform(frame),))
    _check(eq.bearing_witness() and eq.bearing_utilization(1, 0, 5.0, 10.0, 30.0) == 0.0)
    _check(eq.bearing_utilization(0, 1, 5.0, 10.0, 30.0) == float("inf"))
    _check(eq.bearing_utilization(1, 7, 5.0, 10.0, 30.0) == float("inf"))
    _check(eq.bearing_utilization(0, -1, 5.0, 100.0, 30.0) == float("inf"), "a table does not pull")


def test_p17_verifier_rejects_mutated_long_traces() -> None:
    """Mutants of a valid long certificate must fail in the incremental replay as well."""
    items: List[Item] = []
    for course in range(30):
        off = 40 * (course % 2)
        items += [("3001", 0, (0, 80 * k + off, 24 * course)) for k in range(3)]
    _, data = _certificate(items)
    _check(_verify(data).verified)
    n = len(items)

    late = copy.deepcopy(data)
    ops = list(late["execution_operations"])
    ops.insert(n - 1, ops.pop(3))  # a first-course neighbour arrives after what stands on it
    ops.insert(0, ops.pop(60))
    late["execution_operations"] = ops
    _check(not _verify(late).verified)

    gone = copy.deepcopy(data)
    drop = {int(gone["execution_operations"][k]["instance_ids"][0]) for k in range(45, 48)}
    gone["execution_operations"] = [o for o in gone["execution_operations"] if int(o["instance_ids"][0]) not in drop]
    gone["placed_parts"] = [p for p in gone["placed_parts"] if int(p["instance_id"]) not in drop]
    gone["matched_port_pairs"] = [
        p for p in gone["matched_port_pairs"] if int(p[0][0]) not in drop and int(p[1][0]) not in drop
    ]
    rep = _verify(gone)  # a missing course leaves everything above it in the air
    _check(not rep.verified and not rep.prefix_mechanics_valid)

    clash = copy.deepcopy(data)
    for rows in (clash["placed_parts"], clash["execution_operations"]):
        rows[70]["pos"] = list(rows[67]["pos"])
    rep = _verify(clash)
    _check(not rep.verified and not rep.csg_2ldu_collision_free)


def test_p17_replay_box_table_matches_pairwise_boxes() -> None:
    rng = np.random.default_rng(3)
    for _ in range(300):
        lo = rng.integers(-4, 5, size=(9, 3))
        hi = lo + rng.integers(1, 6, size=(9, 3))
        boxes = [LDUBox(*(int(v) for v in (*a, *b))) for a, b in zip(lo, hi)]
        new, old = boxes[:2], boxes[2 : 2 + int(rng.integers(0, 8))]
        table = iv._ReplayBoxTable()
        table.add(old)
        _check(table.collides(new) == any(a.intersects(b) for a in new for b in old))
        _check(table.has_corridor(new) == iv._boxes_have_continuous_half_ray_corridor(new, old))


# --- Surface part variety and part colour ---------------------------------------------------------


def _dome(n: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Closed low-poly dome, 10 studs wide, that needs slopes, plates and tiles."""
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    rings = [(100.0, 0.0), (98.0, 40.0), (85.0, 80.0), (60.0, 110.0), (25.0, 130.0)]
    verts = [[100.0 + r * np.cos(a), 100.0 + r * np.sin(a), z] for r, z in rings for a in ang]
    verts += [[100.0, 100.0, 0.0], [100.0, 100.0, 134.0]]
    faces: List[List[int]] = []
    for k in range(len(rings) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            faces += [[a, b, b + n], [a, b + n, a + n]]
    top = (len(rings) - 1) * n
    for i in range(n):
        faces += [[len(rings) * n, (i + 1) % n, i], [len(rings) * n + 1, top + i, top + (i + 1) % n]]
    return np.asarray(verts), np.asarray(faces, dtype=np.int32)


def _realize_dome(**options: Any) -> Any:
    verts, faces = _dome()
    target, _ = tb.voxelize_triangle_mesh_to_target_field(verts, faces, max_xy_studs=10, max_z_courses=8)
    surface = tb.AdaptiveSurfaceTarget.from_triangle_mesh(verts, faces, max_xy_studs=10, max_z_courses=8)
    return tb.TopoBrickKernel().realize(
        target,
        part_retrieval="open_catalog_top_k",
        surface_refinement="open_catalog_sculpted",
        adaptive_mesh_target=surface,
        **options,
    )


def _placed(res: Any) -> List[Tuple[Any, ...]]:
    return [
        (p.part_id, p.pose.rot_id, p.pose.pos, p.color_id) for _, p in sorted(res.assembly.placed_parts.items())
    ]


def test_p17_repetition_option_default_is_unchanged_and_reversed_mode_uses_fewer_part_types() -> None:
    base = _realize_dome()
    explicit = _realize_dome(surface_part_variety="reward_variety", part_color_mode="mean")
    _check(_placed(base) == _placed(explicit))
    _check("surface_part_variety" not in base.route_provenance.ignored_nondefault_options)

    repeat = _realize_dome(surface_part_variety="prefer_repetition")
    _check("surface_part_variety" in repeat.route_provenance.consumed_options)
    _check(repeat.certificates.prefix_mechanics.status.value == "PASS")
    n_base = len({p[0] for p in _placed(base)})
    n_repeat = len({p[0] for p in _placed(repeat)})
    _check(n_repeat < n_base, f"part types: repetition {n_repeat}, variety {n_base}")


def test_p17_repetition_score_applies_to_visible_faces_only() -> None:
    solid = np.zeros((12, 12, 12), dtype=bool)
    solid[1:11, 1:11, 0:11] = True
    pref = RepetitionPreference(solid)
    inside, side, top = LDUBox(20, 20, 6, 40, 40, 24), LDUBox(5, 20, 6, 25, 40, 24), LDUBox(20, 20, 48, 40, 40, 66)
    _check(not pref.is_visible([inside]) and pref.is_visible([side]) and pref.is_visible([top]))
    _check(pref.score(0, 2.0, 0.5, 6, True) == 0.0)
    _check(pref.score(3, 2.0, 0.5, 6, True) == 3.5 and pref.score(9, 2.0, 0.5, 6, True) == 5.0)
    _check(pref.score(3, 2.0, 0.5, 6, False) == 0.0)


def test_p17_unknown_option_values_are_rejected() -> None:
    box = tb.TargetShapeBoxes(boxes=(LDUBox(0, 0, 0, 80, 40, 24),))
    kernel = tb.TopoBrickKernel()
    for bad in ({"surface_part_variety": "more"}, {"part_color_mode": "median"}):
        with pytest.raises(ValueError):
            kernel.realize(box, surface_refinement="open_catalog_sculpted", **bad)


def test_p17_options_are_reported_as_ignored_where_they_have_no_effect() -> None:
    box = tb.TargetShapeBoxes(boxes=(LDUBox(0, 0, 0, 80, 40, 24),))
    res = tb.TopoBrickKernel().realize(box, surface_part_variety="prefer_repetition", part_color_mode="majority")
    ignored = res.route_provenance.ignored_nondefault_options
    _check("surface_part_variety" in ignored and "part_color_mode" in ignored)


def test_p17_majority_colour_picks_a_real_colour_instead_of_a_blend() -> None:
    """Five yellow samples and three black ones: the mean is a dark olive, the majority is yellow."""
    xs = np.linspace(2.0, 38.0, 8)
    pts = np.array([[x, 20.0, 12.0] for x in xs])
    rgb = np.array([[242, 205, 55]] * 5 + [[5, 19, 29]] * 3, dtype=np.uint8)
    chosen = {}
    for mode in ("mean", "majority"):
        st = AssemblyState()
        iid = st.place_root_part("3001", LDUFrame(0, (0, 0, 0)), is_grounded=True)
        iid = getattr(iid, "instance_id", iid)
        assign_perceptual_ldraw_colors(st, pts, rgb, part_color_mode=mode)
        chosen[mode] = st.placed_parts[iid].color_id
        default = AssemblyState()
        default.place_root_part("3001", LDUFrame(0, (0, 0, 0)), is_grounded=True)
        assign_perceptual_ldraw_colors(default, pts, rgb)
        if mode == "mean":
            _check(next(iter(default.placed_parts.values())).color_id == chosen["mean"])
    _check(chosen["majority"] == 14, str(chosen))
    _check(chosen["mean"] not in (0, 14), str(chosen))


# `60592` frame + `60601` glass, exported by release `5.4.1`
CERTIFICATE_FROM_V541 = """
{"assembly_mode": "cubic_ldu", "cached_dependencies": ["scipy.optimize.linprog:highs",
"EXTENDED_BRICK_CATALOG"], "catalog_sha256":
"e94bda3e7d96448ec319c571629d86a97d23d5c404f3780138327aff40d03e7d", "claimed_certificates": {"geometry":
"PASS", "insertion": "PASS", "inventory": "NOT_APPLICABLE", "loop_closure": "NOT_APPLICABLE",
"model_agreement": "NOT_APPLICABLE", "perturbation_mechanics": "NOT_APPLICABLE", "physical_validation":
"UNKNOWN", "prefix_mechanics": "PASS", "static_mechanics": "PASS"}, "colored_inventory_spec": null,
"execution_operations": [{"color_id": 15, "gravity_unit": [0.0, 0.0, -1.0], "instance_ids": [0],
"is_grounded": true, "op_type": "PLACE_PART", "part_id": "60592", "pos": [0, 0, 0], "rot_id": 0, "subtrace":
[], "temp_support_tag": ""}, {"color_id": 15, "gravity_unit": [0.0, 0.0, -1.0], "instance_ids": [1],
"is_grounded": false, "op_type": "PLACE_PART", "part_id": "60601", "pos": [0, 20, 0], "rot_id": 1, "subtrace":
[], "temp_support_tag": ""}], "forbidden_support_boxes": [], "foundation_policy": "clutched_baseplate",
"ground_plane_z_ldu": 0.0, "inventory_spec": null, "joint_assumptions": {"ball_joint_friction_moment_ldu_g":
220.0, "clutch_force_capacity_grams": 99.9, "coulomb_friction_coeff": 0.6, "friction_coeff": 0.5,
"locking_hinge_detent_moment_ldu_g": 380.0, "moment_arm_capacity_ldu": 40.0, "normal_crush_ratio": 25.0},
"license_filter": "all", "lp_witness_summary": {"eta_value": 0.004204204204204204, "is_stable": true,
"max_eq_residual_g": 0.0, "max_ub_violation": 0.0, "num_equality_rows": 6, "num_inequality_rows": 1,
"num_variables": 13, "patch_count": 1, "peak_utilization": 0.004204204204204204}, "matched_port_pairs": [[[0,
4], [1, 0]]], "placed_parts": [{"color_id": 15, "instance_id": 0, "is_grounded": true, "part_id": "60592",
"pos": [0, 0, 0], "rot_id": 0}, {"color_id": 15, "instance_id": 1, "is_grounded": false, "part_id": "60601",
"pos": [0, 20, 0], "rot_id": 1}], "schema_version": "1.1.1", "support_policy": "none", "target_sha256":
"no_target", "tolerances": {"eq_residual_tol_g": 1e-05, "fine_csg_voxel_ldu": 2.0, "ub_violation_tol": 1e-05}}
"""


# --- Window glass and panes -----------------------------------------------------------------------

# Official `.dat` bounds (LDraw x, y, z), measured over every vertex of the part and its subfiles
DAT_BOUNDS = {
    "60601": ((-16.5, 16.5), (2.0, 41.0), (-7.0, -3.0)),
    "60602": ((-16.5, 16.5), (2.0, 65.0), (-7.0, -3.0)),
    "60607": ((-3.75, 3.75), (-1.0, 61.0), (-31.5, 3.75)),
    "60608": ((-4.0, 4.0), (-1.0, 61.0), (-32.0, 4.0)),
    "60621": ((-4.0, 68.0), (2.75, 137.25), (-8.0, 8.0)),
    "60623": ((-4.0, 67.0), (3.0, 137.0), (-7.0, 7.0)),
}


def _dat_bounds_in_kernel_frame(pid: str) -> Tuple[np.ndarray, np.ndarray]:
    line = _topo_brick_se3_to_ldraw_line(pid, ContinuousSE3Pose.identity()).split()
    pos, rot = np.array(line[2:5], dtype=float), np.array(line[5:14], dtype=float).reshape(3, 3)
    corners = np.array(np.meshgrid(*DAT_BOUNDS[pid])).reshape(3, -1)
    world = rot @ corners + pos[:, None]
    zup = np.stack([world[0], world[2], -world[1]])
    return zup.min(axis=1), zup.max(axis=1)


@pytest.mark.parametrize("pid", sorted(DAT_BOUNDS))
def test_p17_pane_boxes_match_official_dat_bounds(pid: str) -> None:
    def worst(prim: Any) -> float:
        box = prim.hull_boxes[0]
        lo, hi = _dat_bounds_in_kernel_frame(pid)
        return float(
            max(
                abs(0.5 * (lo[0] + hi[0]) - 0.5 * (box.xmin + box.xmax)),
                abs(0.5 * (lo[1] + hi[1]) - 0.5 * (box.ymin + box.ymax)),
                abs(lo[2] - box.zmin),
            )
        )

    _check(worst(get_brick_primitive(pid)) <= 1.0)


def _window(frame: str, panes: Sequence[Tuple[str, int, Tuple[int, int, int]]]) -> Tuple[Any, Dict[str, Any], Any]:
    st = AssemblyState()
    st.place_root_part(frame, LDUFrame(0, (0, 0, 0)), is_grounded=True)
    for pid, rot, pos in panes:
        st.place_root_part(pid, LDUFrame(rot, pos), is_grounded=False)
    kernel = tb.TopoBrickKernel()
    certs = kernel.certify(st, foundation_policy="clutched_baseplate")
    art = iv.export_certificate_artifact(
        st, certs, validator=kernel.validator, foundation_policy="clutched_baseplate"
    )
    return st, art.to_json_dict(), certs


@pytest.mark.parametrize(
    "frame, panes",
    [
        ("60592", [("60601", 0, (0, 0, 0))]),
        ("60593", [("60602", 0, (0, 0, 0))]),
        ("60598", [("60608", 0, (25, -2, 8)), ("60608", C4_Z_ROT_IDS[2], (25, 62, 8))]),
        ("60598", [("60607", 0, (25, -2, 8)), ("60607", C4_Z_ROT_IDS[2], (25, 62, 8))]),
        ("60596", [("60621", 0, (-5, -2, 7))]),
        ("60596", [("60623", C4_Z_ROT_IDS[2], (-5, 62, 7))]),
        ("60599", [("60623", 0, (25, -2, 7))]),
    ],
)
def test_p17_glass_and_panes_seat_in_their_frames(frame: str, panes: Any) -> None:
    st, data, _ = _window(frame, panes)
    joined = {iid for pair in st.matched_port_pairs.items() for iid, _ in pair}
    _check(len(joined) == 1 + len(panes), "a pane is not connected to its frame")
    _check(data["schema_version"] == "1.2.0")
    rep = _verify(data)
    _check(rep.verified, str(rep.failure_reasons))


# Hinge axis of a pane or door and hinge holes of the frame, both in official LDraw coordinates
@pytest.mark.parametrize(
    "frame, hole_ld, pane, pin_ld, pos",
    [
        ("60592", (0.0, 21.5, -5.0), "60601", (0.0, 21.5, -5.0), (0, 0, 0)),
        ("60598", (-32.0, 34.0, -15.0), "60608", (0.0, 30.0, 0.0), (25, -2, 8)),
        ("60596", (-32.0, 70.0, 5.0), "60623", (0.0, 70.0, 0.0), (-5, -2, 7)),
        ("60599", (-32.0, 70.0, -15.0), "60621", (0.0, 70.0, 0.0), (25, -2, 7)),
    ],
)
def test_p17_exported_pins_meet_the_official_holes(
    frame: str, hole_ld: Any, pane: str, pin_ld: Any, pos: Tuple[int, int, int]
) -> None:
    def world(pid: str, point: Any, at: Tuple[int, int, int]) -> np.ndarray:
        pose = ContinuousSE3Pose.from_matrix_and_pos(np.eye(3), tuple(float(c) for c in at))
        line = _topo_brick_se3_to_ldraw_line(pid, pose).split()
        return np.array(line[5:14], dtype=float).reshape(3, 3) @ np.array(point) + np.array(line[2:5], dtype=float)

    gap = float(np.max(np.abs(world(frame, hole_ld, (0, 0, 0)) - world(pane, pin_ld, pos))))
    _check(gap <= 0.5, f"{pane} sits {gap} LDU away from its hole in {frame}")


# Top studs drawn in the official `.dat` files, LDraw `(x, z)` at `y = 0`. The studs next to the hinge
# (`x = +/-30`) have a notch for the pin and are drawn inline, not through a stud subfile.
DAT_TOP_STUDS = {
    "60596": ((-30, 0), (-10, 0), (10, 0), (30, 0)),
    "60598": tuple((x, z) for z in (-10, 10) for x in (-30, -10, 10, 30)),
    "60599": tuple((x, z) for z in (-10, 10) for x in (-30, -10, 10, 30)),
}


@pytest.mark.parametrize("pid", sorted(DAT_TOP_STUDS))
def test_p17_frames_keep_all_official_top_studs_and_port_ids(pid: str) -> None:
    line = _topo_brick_se3_to_ldraw_line(pid, ContinuousSE3Pose.identity()).split()
    pos, rot = np.array(line[2:5], dtype=float), np.array(line[5:14], dtype=float).reshape(3, 3)
    official = set()
    for x, z in DAT_TOP_STUDS[pid]:
        w = rot @ np.array([x, 0.0, z]) + pos
        official.add((round(w[0]), round(w[2]), round(-w[1])))
    prim, old = get_brick_primitive(pid), LEGACY_PART_PRIMITIVES[pid]
    _check({p.local_frame.pos for p in prim.ports if p.polarity > 0} == official)
    _check([p.port_id for p in prim.ports] == list(range(len(prim.ports))))
    _check(old.ports[-1].connector_type == ConnectorType.CLIP_3_18MM)
    _check(prim.ports[: len(old.ports) - 1] == old.ports[:-1], "a real port changed")

    # A brick on each outer stud is held and verified
    kernel = tb.TopoBrickKernel()
    for port in (p for p in prim.ports if p.polarity > 0):
        st = AssemblyState()
        st.place_root_part(pid, LDUFrame(0, (0, 0, 0)), is_grounded=True)
        st.place_root_part("3005", LDUFrame(0, port.local_frame.pos), is_grounded=False)
        certs = kernel.certify(st, foundation_policy="clutched_baseplate")
        art = iv.export_certificate_artifact(
            st, certs, validator=kernel.validator, foundation_policy="clutched_baseplate"
        )
        rep = _verify(art.to_json_dict())
        _check(rep.verified, f"{port} {rep.failure_reasons}")


@pytest.mark.parametrize("pid, n_ports", [("15207", 4), ("4865b", 2)])
def test_p17_panels_have_no_top_studs(pid: str, n_ports: int) -> None:
    """The `.dat` files of these panels draw nothing above the thin wall."""
    prim, old = get_brick_primitive(pid), LEGACY_PART_PRIMITIVES[pid]
    _check(prim.ports == old.ports[:n_ports] and all(p.polarity < 0 for p in prim.ports))
    top = max(b.zmax for b in prim.hull_boxes)
    st = AssemblyState()
    st.place_root_part(pid, LDUFrame(0, (0, 0, 0)), is_grounded=True)
    st.place_root_part("3005", LDUFrame(0, (0, 0, top)), is_grounded=False)
    _check(not st.matched_port_pairs)


@pytest.mark.parametrize("frame", ["60596", "60598", "60599"])
@pytest.mark.parametrize("pane", ["60601", "60602", "60607", "60608"])
def test_p17_nothing_hangs_in_the_opening_of_a_frame(frame: str, pane: str) -> None:
    """Glass has no seat in these frames, and a window pane only one at the height of the window frame."""
    seats = []
    port = get_brick_primitive(pane).ports[0]
    for seat in get_brick_primitive(frame).ports:
        for rot in range(24):
            turned = LDUFrame(rot, (0, 0, 0)).compose(port.local_frame).pos
            at = tuple(a - b for a, b in zip(seat.local_frame.pos, turned))
            st = AssemblyState()
            st.place_root_part(frame, LDUFrame(0, (0, 0, 0)), is_grounded=True)
            try:
                st.place_root_part(pane, LDUFrame(rot, at), is_grounded=False)
            except ValueError:
                continue
            if st.matched_port_pairs:
                seats.append((seat.port_id, at[2]))
    allowed = frame == "60598" and pane in ("60607", "60608")
    _check(bool(seats) == allowed and all(z == 8 for _, z in seats), str(seats))


def test_p17_certificates_without_corrected_parts_keep_schema_and_digest() -> None:
    _, data = _certificate(_tower_with_arm(3, 0))
    _check(data["schema_version"] == "1.1.1")
    _check(data["catalog_sha256"] == PINNED_RELEASE_CATALOG_SHA256_BY_SCHEMA["1.1.1"])
    _check(set(PINNED_RELEASE_CATALOG_SHA256_BY_SCHEMA) == set(iv.SUPPORTED_CERTIFICATE_SCHEMAS))
    for schema, digest in PINNED_RELEASE_CATALOG_SHA256_BY_SCHEMA.items():
        _check(iv.compute_catalog_sha256(schema, recompute_from_disk=True) == digest, schema)


def test_p17_old_certificates_with_old_pane_data_still_verify() -> None:
    """A certificate written by release `5.4.1` is replayed with the records it was made with."""
    data = json.loads(CERTIFICATE_FROM_V541)
    rep = _verify(data)
    _check(rep.verified, str(rep.failure_reasons))
    with legacy_part_data():
        _check(get_brick_primitive("60601") is LEGACY_PART_PRIMITIVES["60601"])
    _check(get_brick_primitive("60601") is not LEGACY_PART_PRIMITIVES["60601"])
    _check(set(LEGACY_PART_PRIMITIVES) == set(CORRECTED_PART_IDS))
    _check(rep.superseded_part_data == ("60601",), "the report says that old records were used")
    strict = _verify(data, accept_superseded_part_data=False)
    _check(not strict.verified and strict.failure_reasons == ("superseded_part_data:60601",))
    # Under the new schema the same content has the wrong digest
    data["schema_version"] = "1.2.0"
    _check("catalog_sha256_mismatch" in _verify(data).failure_reasons)


def test_p17_relabelled_certificate_does_not_hide_the_old_records() -> None:
    """A pane outside its hinge plane fits only the old records; relabelling the schema has to be visible."""
    _, data, _ = _window("60596", [("60621", 0, (-5, -2, 7))])
    _check(_verify(data).superseded_part_data == ())
    for rows in (data["placed_parts"], data["execution_operations"]):
        rows[1]["part_id"], rows[1]["pos"] = "3005", [0, 0, 144]
    data["matched_port_pairs"] = [[[0, 4], [1, 0]]]
    _check(_verify(data).verified)
    data["schema_version"], data["catalog_sha256"] = "1.1.1", PINNED_RELEASE_CATALOG_SHA256_BY_SCHEMA["1.1.1"]
    _check(_verify(data).superseded_part_data == ("60596",))
    _check(not _verify(data, accept_superseded_part_data=False).verified)
    obligations = iv.build_relying_party_obligations(accept_superseded_part_data=False)
    _check(obligations.accept_superseded_part_data is False)


def test_p17_glass_on_the_wrong_side_of_its_frame_is_refused() -> None:
    """The certifier only mates ports that face the same way; the verifier has to do so for new certificates."""
    _, data, _ = _window("60592", [("60601", 0, (0, 0, 0))])
    _check(_verify(data).verified)
    for rows in (data["placed_parts"], data["execution_operations"]):
        rows[1].update(rot_id=1, pos=[0, 20, 0])
    with pytest.raises(ValueError):
        _window("60592", [("60601", 1, (0, 20, 0))])
    rep = _verify(data)
    _check(not rep.verified and not rep.static_mechanics_valid, str(rep.failure_reasons))


def test_p17_schema_without_pinned_catalogue_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _, data, _ = _window("60592", [("60601", 0, (0, 0, 0))])
    art = iv.VersionedCertificateArtifact.from_json_dict(data)
    _check(art.schema_version == "1.2.0" and iv.verify_certificate_independently(art).verified, "the release pins it")
    pins = dict(PINNED_RELEASE_CATALOG_SHA256_BY_SCHEMA)
    digest = pins.pop("1.2.0")
    monkeypatch.setattr(iv, "PINNED_RELEASE_CATALOG_SHA256_BY_SCHEMA", pins)
    rep = iv.verify_certificate_independently(art)
    _check(not rep.verified and rep.failure_reasons == ("no_pinned_release_catalog:1.2.0",), str(rep.failure_reasons))
    _check(_verify(data, trusted_custom_catalog_sha256=digest).verified, "a caller may still trust the digest itself")
    pins["1.2.0"] = "0" * 64
    rep = iv.verify_certificate_independently(art)
    _check(rep.failure_reasons == ("local_catalog_differs_from_pinned_release",))
    pins["1.2.0"] = digest
    _check(iv.verify_certificate_independently(art).verified)


def test_p17_release_version_is_stated_alike_everywhere() -> None:
    root = Path(__file__).resolve().parents[2]
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    _check(tb.__version__ == version and tuple(int(n) for n in version.split(".")) >= (5, 5, 0), version)
    for name, line in {
        "CITATION.cff": f"\nversion: {version}\n",
        "Dockerfile": f'\nLABEL version="{version}"\n',
        "README.md": f"version = {{{version}}}",
        "src/topo_brick/api.py": f"(`v{version}`,",
        "docs/system-architecture-and-interfaces.md": f"`v{version}`",
    }.items():
        _check(line in (root / name).read_text(encoding="utf-8"), f"{name} does not state {version}")
    _check((root / "docs" / f"release-notes-v{version}.md").is_file())


def test_p17_old_and_new_part_records_never_share_a_cache() -> None:
    """Certify a frame with a pane under one set of records, then the other, in both orders."""

    def ports(pid: str) -> Any:
        return port_manifold._get_placed_world_ports(pid, LDUFrame(0, (0, 0, 0)))

    new = {pid: ports(pid) for pid in sorted(CORRECTED_PART_IDS)}
    with legacy_part_data():
        old = {pid: ports(pid) for pid in sorted(CORRECTED_PART_IDS)}
        for pid, seen in old.items():
            _check(len(seen) == len(LEGACY_PART_PRIMITIVES[pid].ports) and seen != new[pid], pid)
        st = AssemblyState()
        st.place_root_part("60592", LDUFrame(0, (0, 0, 0)), is_grounded=True)
        st.place_root_part("60601", LDUFrame(1, (0, 20, 0)), is_grounded=False)
        _check(len(st.matched_port_pairs) == 2)
        kernel = tb.TopoBrickKernel()
        certs = kernel.certify(st, foundation_policy="clutched_baseplate")
        art = iv.export_certificate_artifact(
            st, certs, validator=kernel.validator, foundation_policy="clutched_baseplate"
        )
    _check(art.schema_version == "1.1.1" and _verify(art.to_json_dict()).verified)
    _check({pid: ports(pid) for pid in new} == new)
    st, data, _ = _window("60592", [("60601", 0, (0, 0, 0))])
    _check(len(st.matched_port_pairs) == 2 and data["schema_version"] == "1.2.0" and _verify(data).verified)


def test_p17_corrected_part_as_temporary_support_raises_the_schema() -> None:
    st = _state([("3001", 0, (0, 0, 0)), ("3001", 0, (0, 0, 24))])
    first, second = (
        AtomicBuildStep(AtomicOpType.PLACE_PART, (iid,), p.part_id, p.pose, p.is_grounded)
        for iid, p in sorted(st.placed_parts.items())
    )
    prop = AtomicBuildStep(
        AtomicOpType.ADD_TEMP_SUPPORT, (), "60596", LDUFrame(0, (200, 0, 0)), True, temp_support_tag="prop"
    )
    gone = AtomicBuildStep(AtomicOpType.REMOVE_TEMP_SUPPORT, temp_support_tag="prop")
    trace = ExecutionTrace((first, prop, second, gone), allow_temp_supports=True)
    kernel = tb.TopoBrickKernel()
    certs = kernel.certify(st, foundation_policy=TABLE, execution_trace=trace)
    art = iv.export_certificate_artifact(st, certs, validator=kernel.validator, foundation_policy=TABLE)
    data = art.to_json_dict()
    if not any(o["op_type"] == "ADD_TEMP_SUPPORT" for o in data["execution_operations"]):
        raise AssertionError("the temporary support is missing from the exported trace")
    _check(data["schema_version"] == "1.2.0")
    _check(_verify(data).verified, str(_verify(data).failure_reasons))


# --- Rescaled interior-point retry ----------------------------------------------------------------


def _wall_items(bricks: int, courses: int) -> List[Item]:
    return [
        ("3001", 0, (0, 80 * k + 40 * (course % 2), 24 * course)) for course in range(courses) for k in range(bricks)
    ]


def test_p17_verifier_rescaled_retry_keeps_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the first interior-point run ends without a result, the rescaled retry gives the same verdict."""
    real = iv.linprog
    calls: List[str] = []

    def flaky(c: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["method"])
        if len(calls) == 2:  # solve the rescaled LP exactly, so this checks its arithmetic and not the solver
            return real(c, **{**kwargs, "method": "highs", "options": {}})
        res = real(c, **kwargs)
        if len(calls) == 1:
            res.x, res.success, res.status = None, False, 4
        return res

    caps = {"clutch_force_capacity_grams": 99.9, "moment_arm_capacity_ldu": 8.0, "friction_coeff": 0.5}

    def solve(items: Sequence[Item]) -> Tuple[bool, float, float, float]:
        parts = {
            i: {"instance_id": i, "part_id": pid, "rot_id": rot, "pos": list(pos), "is_grounded": pos[2] == 0}
            for i, (pid, rot, pos) in enumerate(items)
        }
        return iv._independent_cubic_equilibrium_lp(parts, TABLE, caps)

    stable = _wall_items(5, 24)
    # A cantilever far beyond the base of the wall
    tipping = stable + [("3001", 0, (0, 400 + 40 * k, 24 * (24 + k))) for k in range(60)]
    for items, expected in ((stable, True), (tipping, False)):
        direct = solve(items)
        calls.clear()
        with monkeypatch.context() as mp:
            mp.setattr(iv, "linprog", flaky)
            retried = solve(items)
        _check(direct[0] == retried[0] == expected, f"{direct} {retried} {calls}")
        if expected:
            _check(calls == ["highs-ipm", "highs-ipm"], str(calls))
            _check(abs(direct[1] - retried[1]) < 1e-5 and max(retried[2:]) < 1e-9)


# --- Reversed port records ------------------------------------------------------------------------

# Parts of the compiled catalogue with a stud or socket whose axis points the wrong way through the part. In
# the first group a joint can be built in which the LP pulls where the boxes press (and the other way round).
REVERSED_JOINTS = (
    "2488c01", "2672", "3185", "32072", "32531a", "572", "642", "643", "644", "90258", "98287",
)  # fmt: skip
REVERSED_PORTS = REVERSED_JOINTS + (
    "23945", "23945p01", "27259", "29115", "3048a", "3048b", "3665a", "3665ap01", "3665b", "47506", "60474",
    "72092", "745", "746",
)  # fmt: skip


def _place(st: AssemblyState, pid: str, frame: LDUFrame, grounded: bool = False) -> int:
    iid = st.place_root_part(pid, frame, is_grounded=grounded)
    return int(getattr(iid, "instance_id", iid))


def _boxes_z(st: AssemblyState, iid: int) -> Tuple[int, int]:
    boxes = st.placed_parts[iid].world_boxes
    return min(b.zmin for b in boxes), max(b.zmax for b in boxes)


def _contradicting_pairs(st: AssemblyState) -> List[Tuple[int, int]]:
    """Joined parts, one above the other, in which compression by the LP row would pull them together."""
    validator, out = SparseStaticEquilibriumValidator(), set()
    for a, b in st.matched_port_pairs.items():
        if a > b:
            continue
        normal_z = validator._port_contact(st.placed_parts, (a, b))[5][2]
        (lo_a, hi_a), (lo_b, hi_b) = _boxes_z(st, a[0]), _boxes_z(st, b[0])
        if (lo_b >= hi_a and normal_z < 0) or (lo_a >= hi_b and normal_z > 0):
            out.add((a[0], b[0]))
    return sorted(out)


@pytest.mark.parametrize("shift, eta", [(-140, 1.3777), (-160, 1.2912)])
def test_p17_finished_model_on_a_reversed_joint_is_refused(shift: int, eta: float) -> None:
    """Default strengths. Release 5.4.1 certifies both models, with a claimed utilization of 0.46 and 0.83."""
    st = AssemblyState()
    _place(st, "2488c01", LDUFrame(0, (0, 0, 24)), True)
    _place(st, "3023", LDUFrame(0, (0, -100, 134)))
    for k in range(47):
        _place(st, "3024", LDUFrame(0, (0, -80, 142 + 8 * k)))
    for k in range(2):
        _place(st, "91405", LDUFrame(0, (shift, shift - 100, 518 + 8 * k)))
    _check(_contradicting_pairs(st) == [(0, 1)])
    kernel = tb.TopoBrickKernel()
    certs = kernel.certify(st, foundation_policy="clutched_baseplate")
    _check(not certs.overall_certified and certs.static_mechanics.status.value == "FAIL")
    _check(abs(certs.static_mechanics.peak_utilization - eta) < 1e-3, str(certs.static_mechanics))
    _check(certs.prefix_mechanics.status.value == "FAIL" and certs.prefix_mechanics.first_unstable_step == 50)
    art = iv.export_certificate_artifact(
        st, certs, validator=kernel.validator, foundation_policy="clutched_baseplate"
    )
    _check(not _verify(art.to_json_dict()).verified)


def _grow_on_reversed_part(rng: np.random.Generator, pid: str, second: bool) -> List[Tuple[str, LDUFrame, bool]]:
    """
    `pid`, turned so that one of its wrong ports is vertical, and up to 9 parts joined to it. With `second` it is
    placed after a plate on that port, because some of its joints can be built only in that order.
    """
    prim = get_brick_primitive(pid)

    def wrong(port: Any) -> bool:
        axis = port.local_frame.z_axis
        k = next(i for i in range(3) if axis[i])
        ends = [
            axis[k] * (edge - port.local_frame.pos[k])
            for b in prim.hull_boxes
            for edge in ((b.xmin, b.xmax), (b.ymin, b.ymax), (b.zmin, b.zmax))[k]
        ]
        return min(ends) >= 0 if port.polarity > 0 else max(ends) <= 0

    studs = (ConnectorType.STANDARD_STUD, ConnectorType.HOLLOW_STUD)
    ports = [p for p in prim.ports if p.connector_type in studs and wrong(p)]
    _check(bool(ports), f"{pid} has no reversed port any more")
    first = ports[int(rng.integers(len(ports)))]
    turns = [r for r in range(24) if LDUFrame(r, (0, 0, 0)).compose(first.local_frame).z_axis[2] != 0]
    rot = int(rng.choice(turns))
    low = min(b.transform(LDUFrame(rot, (0, 0, 0))).zmin for b in prim.hull_boxes)
    items = [(pid, LDUFrame(rot, (0, 0, -low)), True)]
    if second:
        base = get_brick_primitive("3020")
        hosts = [p for p in base.ports if p.polarity == -first.polarity]
        host_port = hosts[int(rng.integers(len(hosts)))].local_frame
        frame = LDUFrame(0, (0, 0, 240)).compose(host_port).compose(first.local_frame.inverse())
        low = min(b.transform(frame).zmin for b in prim.hull_boxes)
        st = AssemblyState()
        try:
            _place(st, "3020", LDUFrame(0, (0, 0, 240)))
            _place(st, pid, frame)
            down = min(240, low)
            items = [("3020", LDUFrame(0, (0, 0, 240 - down)), down == 240)]
            items += [(pid, LDUFrame(frame.rot_id, (*frame.pos[:2], frame.pos[2] - down)), low == down)]
        except ValueError:
            pass
    st = AssemblyState()
    for item in items:
        _place(st, *item)
    for attempt in range(80):
        if len(items) == 10:
            break
        host = 0 if len(items) == 1 and not second else int(rng.integers(max(0, len(items) - 3), len(items)))
        h_pid, h_frame, _ = items[host]
        h_ports = get_brick_primitive(h_pid).ports
        port = first if host == 0 and attempt < 60 else h_ports[int(rng.integers(len(h_ports)))]
        new = str(rng.choice(["3024", "3023", "3022", "3020", "3795", "3005", "3004", "3003", "3001", "26604"]))
        mates = [p for p in get_brick_primitive(new).ports if p.polarity == -port.polarity]
        if port.connector_type not in studs or not mates:
            continue
        mate = mates[int(rng.integers(len(mates)))]
        spin = LDUFrame(int(rng.choice(C4_Z_ROT_IDS)), (0, 0, 0))
        frame = h_frame.compose(port.local_frame).compose(spin).compose(mate.local_frame.inverse())
        if min(b.transform(frame).zmin for b in get_brick_primitive(new).hull_boxes) < 0:
            continue
        try:
            iid = _place(st, new, frame)
        except ValueError:
            continue
        if max(st.compute_support_depths().values()) >= 999:
            st.remove_part(iid)
            continue
        items.append((new, frame, False))
    return items


def test_p17_shortcuts_on_reversed_parts_accept_only_what_the_complete_lp_accepts() -> None:
    """Certifier and verifier, every prefix of random stacks on every part with reversed port records."""
    rng = np.random.default_rng(17)
    accepted, contradicting = Counter(), Counter()
    for pid in REVERSED_PORTS:
        for case in range(24 if pid in REVERSED_JOINTS else 4):
            items = _grow_on_reversed_part(rng, pid, second=case % 4 > 1)
            policy = [TABLE, "clutched_baseplate"][case % 2]
            st = AssemblyState()
            for item in items:
                _place(st, *item)
            strong = tb.TopoBrickKernel().validator.evaluate(st, foundation_policy=policy, _wrench_sink={})
            eta = strong.peak_utilization if strong.is_stable else 0.05
            clutch = float(np.clip(99.9 * eta * rng.choice([0.5, 0.9, 1.1, 3.0]), 0.05, 99.9))
            validator = SparseStaticEquilibriumValidator(clutch_force_capacity_grams=clutch)
            caps = {"clutch_force_capacity_grams": clutch, "moment_arm_capacity_ldu": 40.0, "friction_coeff": 0.5}
            eq = iv._IncrementalPrefixEquilibrium(policy, caps, (0.0, 0.0, -1.0), 0.0, directed_ports=True)
            st, base, deltas, hops, base_ok = AssemblyState(), None, {}, {}, True
            held = True  # False after a prefix with a part in the air: the next one starts from its own solution
            for new, frame, grounded in items:
                iid = _place(st, new, frame, grounded)
                pairs = _contradicting_pairs(st)
                contradicting[pid] += bool(pairs)
                full = validator.evaluate(st, foundation_policy=policy, _wrench_sink={})
                for a, b in pairs:
                    for part, other in ((a, b), (b, a)):
                        entries = [hop[0] for hop in validator._vertical_stud_hops(st, part)]
                        _check(other not in entries, f"{pid}: {part} still has an entry for {other}")
                in_air = max(st.compute_support_depths().values()) >= 999
                if in_air:
                    held = False
                elif base_ok:
                    ok = held and validator.can_extend_plumb_primal_witness(
                        st, iid, deltas, base_witness=base, hop_cache=hops, foundation_policy=tb.FoundationPolicy(policy)
                    )[0]
                    held = True
                    pier_ok, _ = validator.verify_two_pier_bearing_compression(
                        st, foundation_policy=tb.FoundationPolicy(policy)
                    )
                    for kind, claim in (("plumb", ok), ("bearing", pier_ok)):
                        accepted[kind] += claim
                        accepted[kind, bool(pairs)] += claim
                        _check(full.is_stable or not claim, f"{kind} accepts eta {full.peak_utilization}: {items}")
                    base_ok = full.is_stable
                    if full.is_stable and not ok:
                        base = full.primal_witness
                        deltas.clear()
                boxes = tuple(b.transform(frame) for b in get_brick_primitive(new).hull_boxes)
                entry = {
                    "instance_id": iid,
                    "part_id": new,
                    "rot_id": frame.rot_id,
                    "pos": list(frame.pos),
                    "is_grounded": grounded,
                }
                eq.observe(iid, entry, boxes)
                claims = {"v_region": eq.try_extend() is not None, "v_bearing": eq.bearing_witness()}
                solved = eq.full_solve()
                for kind, claim in claims.items():
                    accepted[kind] += claim
                    accepted[kind, bool(pairs)] += claim
                    _check(solved[0] or not claim, f"{kind} accepts eta {solved[1]}: {items}")
                if not in_air and not solved[0] and not base_ok:
                    break
    _check(all(contradicting[p] > 0 for p in REVERSED_JOINTS), str(contradicting))
    _check(all(accepted[k] > 20 for k in ("plumb", "bearing", "v_region", "v_bearing")), str(accepted))


# --- Part standing alone on the table -------------------------------------------------------------


def test_p17_a_part_alone_on_the_table_obeys_the_table_rows() -> None:
    """Crush limit and ground plane, for turned curated parts, against the complete LP."""
    rng = np.random.default_rng(29)
    pids = ["3001", "3005", "91405", "87087", "99780", "3660", "4070", "11211", "3040", "2456"]
    seen = Counter()
    for _ in range(400):
        pid, rot = str(rng.choice(pids)), int(rng.integers(24))
        grams = float(get_brick_primitive(pid).mass_grams)
        validator = SparseStaticEquilibriumValidator(
            clutch_force_capacity_grams=grams * float(rng.choice([0.05, 0.12, 0.14, 0.3])), normal_crush_ratio=2.0
        )
        st = AssemblyState()
        iid = _place(st, pid, LDUFrame(rot, (0, 0, 0)), True)
        ground = float(rng.choice([b.zmin for b in st.placed_parts[iid].world_boxes]))
        full = validator.evaluate(st, foundation_policy=TABLE, ground_plane_z_ldu=ground)
        ok = validator.table_rest_ok(st.placed_parts[iid], ground)
        plumb, _ = validator.can_extend_plumb_primal_witness(
            st, iid, {}, foundation_policy=tb.FoundationPolicy(TABLE), ground_plane_z_ldu=ground
        )
        _check(ok == plumb and (full.is_stable or not ok), f"{pid} {rot} {ground} {full.peak_utilization}")
        seen[(ok, full.is_stable)] += 1
    _check(seen[(True, True)] > 50 and seen[(False, False)] > 50, str(seen))

    weak = tb.TopoBrickKernel(validator=SparseStaticEquilibriumValidator(clutch_force_capacity_grams=0.1, normal_crush_ratio=2.0))
    st = _state([("3001", 0, (0, 0, 0)), ("3001", 0, (200, 0, 0))])
    certs = weak.certify(st, foundation_policy=TABLE)
    _check(certs.static_mechanics.status.value == "FAIL" and certs.prefix_mechanics.status.value == "FAIL")
    _check(certs.prefix_mechanics.first_unstable_step == 0)


# --- Time budget of the linear programs -----------------------------------------------------------

CAPS = {"clutch_force_capacity_grams": 99.9, "moment_arm_capacity_ldu": 8.0, "friction_coeff": 0.5}


def _verifier_parts(items: Sequence[Item]) -> Dict[int, Dict[str, Any]]:
    return {
        i: {"instance_id": i, "part_id": pid, "rot_id": rot, "pos": list(pos), "is_grounded": pos[2] == 0}
        for i, (pid, rot, pos) in enumerate(items)
    }


def test_p17_infeasible_region_widens_but_infeasible_model_is_confirmed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simplex can run for minutes on a region that interior point calls infeasible ("aircraft hangar")."""
    real, calls = iv.linprog, []

    def infeasible_ipm(c: Any, **kwargs: Any) -> Any:
        calls.append((kwargs["method"], dict(kwargs.get("options") or {})))
        res = real(c, **kwargs)
        if kwargs["method"] == "highs-ipm":
            res.x, res.success, res.status = None, False, 2
        return res

    eq = iv._IncrementalPrefixEquilibrium(TABLE, CAPS, (0.0, 0.0, -1.0), 0.0)
    for iid, entry in _verifier_parts(_wall_items(5, 24)).items():
        frame = LDUFrame(entry["rot_id"], tuple(entry["pos"]))
        eq.observe(iid, entry, tuple(b.transform(frame) for b in get_brick_primitive("3001").hull_boxes))
    _check(eq.full_solve()[0])
    monkeypatch.setattr(iv, "linprog", infeasible_ipm)
    before = {k: v.copy() for k, v in eq._x.items()}
    _check(not eq._solve_region(set(eq.parts), [0.0, 0.0, 0.0]))
    _check([m for m, _ in calls] == ["highs-ipm"], str(calls))
    _check(all(np.array_equal(before[k], eq._x[k]) for k in before), "a failed region changed the solution")
    calls.clear()
    _check(eq.full_solve()[0], "simplex overrules a wrong 'infeasible' of the complete LP")
    _check([m for m, _ in calls] == ["highs-ipm", "highs"] and "maxiter" not in calls[1][1], str(calls))
    calls.clear()
    small = set(list(eq.parts)[:12])
    eq._solve_region(small, [0.0, 0.0, 0.0])
    _check([m for m, _ in calls] == ["highs"] and calls[0][1]["maxiter"] == iv._REGION_SIMPLEX_MAXITER)


def test_p17_running_out_of_time_is_never_a_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    items = _wall_items(12, 40)
    parts = _verifier_parts(items)
    ok, eta, _, _ = iv._independent_cubic_equilibrium_lp(parts, TABLE, CAPS)
    _check(ok and eta <= 1.0)
    limits: List[float] = []
    lps: List[Tuple[Any, Dict[str, Any]]] = []
    real = iv.linprog

    def recorded(c: Any, **kwargs: Any) -> Any:
        limits.append(kwargs["options"]["time_limit"])
        lps.append((c, kwargs))
        return real(c, **kwargs)

    monkeypatch.setattr(iv, "linprog", recorded)
    _check(iv._independent_cubic_equilibrium_lp(parts, TABLE, CAPS, deadline_monotonic_s=time.monotonic() + 600)[0])
    c_obj, kwargs = lps[0]
    for budget in (0.01, 0.0):  # HiGHS itself runs out of time, or is not started at all
        limits.clear()
        with pytest.raises(iv.VerifierBudgetExceededError):
            iv._linprog_within_budget(c_obj, time.monotonic() + budget, **kwargs)
        _check(all(0.0 < v <= budget for v in limits) and bool(limits) == (budget > 0.0), str(limits))
    with pytest.raises(iv.VerifierBudgetExceededError):
        iv._independent_cubic_equilibrium_lp(parts, TABLE, CAPS, deadline_monotonic_s=time.monotonic())

    # The whole verifier: every solve sees the remaining time, and a time-out refuses a sound certificate
    _, data = _certificate(items[:60])
    limits.clear()
    rep = _verify(data, resource_limits=iv.VerifierResourceLimits(wall_time_budget_sec=600.0))
    _check(rep.verified and bool(limits) and max(limits) <= 600.0 and limits == sorted(limits, reverse=True))

    def out_of_time(c: Any, **kwargs: Any) -> Any:
        res = real(c, **kwargs)
        res.status, res.success = 1, False  # HiGHS may still return the point it had reached
        return res

    monkeypatch.setattr(iv, "linprog", out_of_time)
    rep = _verify(data)
    _check(not rep.verified and "wall_time_budget_exceeded" in rep.failure_reasons[0], str(rep.failure_reasons))


def test_p17_certifier_budget_does_not_count_earlier_solves() -> None:
    """HiGHS compares its time limit with the run time of all solves of one solver object."""
    validator = SparseStaticEquilibriumValidator()
    big, small = _state(_wall_items(8, 30)), _state(_tower_with_arm(3, 0))
    for use_ipm in (True, False):
        for _ in range(200):
            if static_equilibrium._get_shared_highs_lp(use_ipm=use_ipm).getRunTime() > 0.4:
                break
            validator._lp_memo.clear()
            validator.evaluate(big if use_ipm else _state(_wall_items(3, 6)), foundation_policy=TABLE)
        _check(static_equilibrium._get_shared_highs_lp(use_ipm=use_ipm).getRunTime() > 0.4)
    res = validator.evaluate(small, foundation_policy=TABLE, deadline_monotonic_s=time.monotonic() + 0.3)
    _check(res.is_stable and not res.budget_exceeded, res.status_message)
    validator._lp_memo.clear()
    late = validator.evaluate(big, foundation_policy=TABLE, deadline_monotonic_s=time.monotonic() + 0.005)
    _check(not late.is_stable and late.budget_exceeded, late.status_message)


def test_p17_model_agreement_needs_two_finished_solves(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sub-stud solve that ran out of time used to agree with every unstable model."""
    kernel = tb.TopoBrickKernel()
    st = _state(_tower_with_arm(3, 0))
    _check(kernel.certify(st, verify_model_agreement=True).model_agreement.status.value == "PASS")

    stairs = _state([("3001", 0, (0, 60 * k, 24 * k)) for k in range(12)])
    honest = kernel.certify(stairs, foundation_policy="clutched_baseplate", verify_model_agreement=True)
    _check(honest.static_mechanics.status.value == "FAIL" and honest.model_agreement.status.value == "PASS")
    deadlines: List[Any] = []

    def out_of_time(**kwargs: Any) -> Any:
        deadlines.append(kwargs.get("deadline_monotonic_s"))
        return False, None, "BUDGET_EXCEEDED"

    monkeypatch.setattr(physical_validation, "_solve_lp_highspy_or_scipy", out_of_time)
    late = kernel.certify(
        stairs, foundation_policy="clutched_baseplate", verify_model_agreement=True, max_wall_clock_s=60.0
    )
    _check(len(deadlines) == 1 and deadlines[0] is not None, "the sub-stud solve does not see the time budget")
    _check(late.model_agreement.status.value != "PASS", str(late.model_agreement))


# --------------------------------------------------------------------------- faults found by the last review
def test_p17_a_kernel_forgets_the_joints_of_the_model_before() -> None:
    """Release 5.4.1 certifies the second model when the same kernel has just solved the first one."""

    def model(grounded: Sequence[Tuple[str, Tuple[int, int, int]]]) -> AssemblyState:
        st = AssemblyState()
        for i, (pid, pos) in enumerate(grounded):
            _place(st, pid, LDUFrame(0, pos), i != 1)
        for k in range(48):
            _place(st, "3024", LDUFrame(0, (140, 140, 32 + 8 * k)))
        return st

    big = ("91405", (0, 0, 24))
    sound = model([("3005", (140, 140, 0)), big] + [("3005", (600 + 60 * i, 0, 0)) for i in range(4)])
    corners = [("3005", p) for p in ((300, 0, 0), (0, 300, 0), (300, 300, 0), (660, 0, 0))]
    falls = model([("3005", (20, 20, 0)), big] + corners)  # step 1 is the big plate on one corner
    kernel = tb.TopoBrickKernel()
    _check(kernel.certify(sound, foundation_policy="clutched_baseplate").overall_certified)
    for k in (kernel, tb.TopoBrickKernel()):
        prefix = k.certify(falls, foundation_policy="clutched_baseplate").prefix_mechanics
        _check(prefix.status.value == "FAIL" and prefix.first_unstable_step == 1, str(prefix))


def test_p17_pull_takes_friction_away_in_the_plumb_shortcut() -> None:
    """Steps 94 and 95 load a joint with shear and pull to 1.0013 and 1.0076 times its limit."""
    columns = [  # part, rotation, first position, height step, count
        ("3001", 9, (50, 170, 0), 24, 6), ("3035", 0, (-10, 10, 0), 8, 48), ("3035", 0, (-10, 50, 384), 0, 1),
        ("3035", 0, (-10, 10, 392), 8, 11), ("3035", 0, (-10, 50, 480), 0, 1), ("3007", 0, (10, 170, 360), 96, 2),
        ("3003", 0, (10, 290, 384), 24, 3), ("3003", 0, (10, 290, 480), 24, 2), ("91405", 0, (-130, 250, 528), 8, 3),
        ("3007", 0, (10, 10, 488), 0, 1), ("91405", 0, (-130, -250, 512), 8, 6), ("3001", 0, (10, 390, 552), 0, 1),
        ("3007", 0, (10, 390, 576), 24, 3), ("3007", 9, (90, 170, 336), -24, 8), ("3001", 9, (50, 170, 144), 0, 1),
    ]  # fmt: skip
    st = AssemblyState()
    for pid, rot, (x, y, z), dz, count in columns:
        for k in range(count):
            _place(st, pid, LDUFrame(rot, (x, y, z + dz * k)), z + dz * k == 0)
    prefix = tb.TopoBrickKernel().certify(st, foundation_policy="clutched_baseplate").prefix_mechanics
    _check(prefix.status.value == "FAIL" and prefix.first_unstable_step == 94, str(prefix))


@pytest.mark.parametrize(
    "arm, gravity, stands",
    [
        (0, (0.0, 0.0, 1.0), False),  # upside down
        (0, (0.0, 0.0, 0.0), False),  # no direction
        (0, (0.0, 0.0, -1e200), False),  # its length overflows
        (0, (0.0, 0.0, float("nan")), False),
        (0, (0.0, 0.0, -9.81), True),  # the length does not count
        (1, (0.0, 0.35, -1.0), False),  # tilted towards the arm
        (1, (0.0, -0.35, -1.0), True),  # tilted away from it
    ],
)
def test_p17_a_turned_model_feels_the_whole_gravity_vector(
    arm: int, gravity: Tuple[float, float, float], stands: bool
) -> None:
    items = _tower_with_arm(3, arm, 2 * arm)
    st = _state(items)
    steps = [
        AtomicBuildStep(
            op_type=AtomicOpType.PLACE_PART, instance_ids=(iid,), part_id=p.part_id, pose=p.pose, is_grounded=p.is_grounded
        )
        for iid, p in st.placed_parts.items()
    ]
    steps.append(AtomicBuildStep(op_type=AtomicOpType.REORIENT_ASSEMBLY, gravity_unit=gravity))
    trace = ExecutionTrace(steps=tuple(steps), allow_reorientation=True)
    kernel = tb.TopoBrickKernel()
    certs = kernel.certify(st, foundation_policy=TABLE, execution_trace=trace)
    _check((certs.prefix_mechanics.status.value == "PASS") is stands, str(certs.prefix_mechanics))
    art = iv.export_certificate_artifact(st, certs, validator=kernel.validator, foundation_policy=TABLE).to_json_dict()
    report = _verify(art)
    _check(report.verified is stands, str(report.failure_reasons))


@pytest.mark.parametrize("length, ok", [(1.0, True), (1e-5, True), (9.81, True), (1e-7, False), (1e200, False)])
def test_p17_verifier_ignores_the_length_of_the_gravity_vector(length: float, ok: bool) -> None:
    """Release 5.4.1 multiplies every weight by it, so a short vector hides a build order that falls."""
    policy = "clutched_baseplate"

    def report(order: Sequence[Tuple[str, Tuple[int, int, int]]]) -> Any:
        st = AssemblyState()
        for pid, pos in order:
            _place(st, pid, LDUFrame(0, pos), pos[2] == 0)
        steps = [
            AtomicBuildStep(
                op_type=AtomicOpType.PLACE_PART, instance_ids=(i,), part_id=p.part_id, pose=p.pose, is_grounded=p.is_grounded
            )
            for i, p in st.placed_parts.items()
        ]
        turn = AtomicBuildStep(op_type=AtomicOpType.REORIENT_ASSEMBLY, gravity_unit=(0.0, 0.0, -length))
        trace = ExecutionTrace(steps=(turn, *steps), allow_reorientation=True)
        kernel = tb.TopoBrickKernel()
        certs = kernel.certify(st, foundation_policy=policy, execution_trace=trace)
        art = iv.export_certificate_artifact(st, certs, validator=kernel.validator, foundation_policy=policy)
        data = art.to_json_dict()
        data["claimed_certificates"] = {
            name: "PASS" if claim == "FAIL" else claim for name, claim in data["claimed_certificates"].items()
        }
        return certs.prefix_mechanics.status.value, _verify(data)

    corner, plate = ("3005", (0, 0, 0)), ("91405", (0, 0, 24))
    pillars = [("3005", p) for p in ((300, 0, 0), (0, 300, 0), (300, 300, 0))]
    load = [("3001", (280, 240, 32 + 24 * k)) for k in range(30)]
    falls, sound = [corner, plate, *load, *pillars], [corner, *pillars, plate, *load]
    status, forged = report(falls)
    _check(status == "FAIL" and not forged.verified)
    status, forged = report(sound)
    _check((status == "PASS") is ok and forged.verified is ok, f"{status} {forged.failure_reasons}")
