"""D6 v3 (data-curation-plan 11A item 13): reference clips moved onto Forge rigs, varied, and accepted by measurement.

The Mesh2Motion files need Blender, so these tests build their "reference" from engine-made clips on template rigs and
register a role map for it; every rule the real references go through is exercised here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, rest_world
from text2model_forge.articulation.retarget import retarget
from text2model_forge.learn.synth import reference as R
from text2model_forge.learn.synth import v3
from text2model_forge.learn.synth.engine import synthesize
from text2model_forge.learn.synth.program import parse
from text2model_forge.learn.synth.rigs import body_scale, make_rig

WALK = {"brief": "x", "rig": "template:dragon", "duration_s": 2.0, "loop": True, "root": {"path": "still"},
        "gait": {"pattern": "walk", "cycle_s": 1.0, "duty": 0.65, "lift_h": 0.05}}
IDLE = {"brief": "x", "rig": "template:dragon", "duration_s": 2.0,
        "layers": [{"joints": "spine_02", "amp_deg": 2, "period_s": 2.0}]}


def _self_reference(spec, clips: dict[str, MotionClip], rig: str = "test/dragon") -> dict:
    """A reference rig that is a template rig itself: every template joint plays its own role."""
    R.ROLE_MAPS[rig] = {j.semantic: j.joint_id for j in spec.joints if j.semantic}
    return {"spec": spec, "clips": clips, "rig": rig, "source_sha256": "test", "fps_source": 30.0}


@pytest.fixture()
def dragon_reference(monkeypatch):
    spec = make_rig("dragon", seed=3)
    walk, _ = synthesize(parse(WALK)[0], spec)
    idle, _ = synthesize(parse(IDLE)[0], spec)
    monkeypatch.setattr(R, "CHAINS", {**R.CHAINS})
    reference = _self_reference(spec, {"Walk": walk, "Idle": idle})
    yield reference
    R.ROLE_MAPS.pop("test/dragon", None)


# --------------------------------------------------------------------------- role maps and chains


def test_a_tail_is_shared_out_by_position_whatever_its_bone_count() -> None:
    short, long = make_rig("dragon", "L1", seed=3), make_rig("dragon", "L3", seed=3)
    for spec, count in ((short, 6), (long, 10)):
        mapping = R.role_mapping("mesh2motion/dragon", spec)
        tail = [mapping[j.joint_id] for j in spec.joints if j.semantic and j.semantic.startswith("tail_")]
        assert len(tail) == count and tail[0] == "tail_1" and tail[-1] == "tail_tip"
        assert tail == sorted(tail, key=["tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_tip"].index)


def test_a_serpent_chain_runs_head_to_tail_over_a_root_behind_its_neck() -> None:
    spec = make_rig("serpent", "L1", seed=3)
    mapping = R.role_mapping("mesh2motion/snake", spec)
    by_semantic = {j.semantic: mapping[j.joint_id] for j in spec.joints if j.joint_id in mapping}
    assert by_semantic["head"] == "head" and by_semantic["spine_08"] == "tail_tip"
    order = ["head", "neck"] + [f"tail{n:02d}" for n in range(1, 21)] + ["tail_tip"]
    path = [by_semantic[s] for s in ("head", "neck_03", "neck_02", "neck_01", "pelvis", "spine_01", "spine_04", "spine_08")]
    assert [order.index(b) for b in path] == sorted(order.index(b) for b in path)


def _chain(points: list[tuple[str, tuple[float, float, float]]], family: str = "serpent"):
    """A straight chain whose first point is the root; each joint's parent is the point before it."""
    from text2model_forge.articulation.contracts import ArticulationSpec, Joint

    joints = []
    for n, (name, at) in enumerate(points):
        parent = points[n - 1] if n else None
        offset = np.subtract(at, parent[1]) if parent else np.asarray(at, dtype=float)
        joints.append(Joint(joint_id=name, parent_id=parent[0] if parent else None, kind="ball",
                            translation=tuple(float(x) for x in offset), rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                            swing_limit=3.0, confidence=1.0))
    return ArticulationSpec(source_sha256="0" * 64, family=family, coordinate_system="z-up", joints=joints)


def test_reversed_chains_keep_a_segment_that_hangs_the_other_way_from_flipping() -> None:
    """A snake rig hung from its head, moved onto one rooted at its tail: every segment points the other way.

    The source's root (its head end) tips 30 degrees about X, so its head ends half a unit below its neighbour. The
    target's head segment must do the same, and stay ahead of the body instead of flipping back over it."""
    xs = [0.0, 1.0, 2.0, 3.0]
    target = _chain([(f"t{k}", (0.0, -x, 0.1)) for k, x in enumerate(xs)])                    # tail first, head last
    source = _chain([(f"s{k}", (0.0, -x, 0.1)) for k, x in reversed(list(enumerate(xs)))])     # head first
    # The same places, opposite bone directions. t3 is left unmapped, so t2's direction is read from the source bone's
    # own child (s1, behind it): the case where an unaligned reversal flips the segment.
    mapping = {f"t{k}": f"s{k}" for k in range(3)}
    half = np.radians(30.0) / 2
    up = np.array([np.sin(half), 0.0, 0.0, np.cos(half)])                  # about +X: the head (at -Y) tips up
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (4, 4, 1))
    rotations[:, 0] = up                                                    # s3 (the head end, the root) turns
    still = MotionClip(fps=30.0, joint_ids=[j.joint_id for j in source.joints], rotations=rotations,
                       root_translation=np.zeros((4, 3)))

    s = joint_positions(clip_world(source, still))[0]
    source_drop = float(s[0, 2] - s[1, 2])                       # s3 (index 0, the head) against s2: -0.5
    moved, _ = retarget(still, source, target, mapping=mapping, scale_root=False, reversed_chains=True)
    p = joint_positions(clip_world(target, moved))[0]
    assert abs(float(p[3, 2] - p[2, 2]) - source_drop) < 0.05 and source_drop < -0.4
    assert p[3, 1] < p[2, 1]                                     # the head (t3) is still ahead (-Y) of its neighbour


def test_a_variant_whose_body_moves_far_more_than_its_reference_is_rejected_in_both_branches(dragon_reference) -> None:
    recipe = v3.Recipe("idle", "Idle", loop=True, lead="none", checks=v3.STANDING)
    target = make_rig("dragon", "L1", seed=101)
    clip, params = v3.make_variant(recipe, dragon_reference, target, "dragon", np.random.default_rng(0), {})
    lively = {**params, "reference_energy_h_s": 0.5, "energy_h_s": 1.5, "energy_ratio": 3.0}
    quiet = {**params, "reference_energy_h_s": 0.02, "energy_h_s": 0.4, "energy_ratio": 20.0}
    for case in (lively, quiet):
        ok, reasons, _ = v3.accept(recipe, target, clip, "dragon", case)
        assert not ok and any("reference envelope" in r for r in reasons), case



def test_a_source_that_walks_through_the_world_is_captioned_forward_and_not_in_place(dragon_reference) -> None:
    """A mocap walk (100STYLE) keeps its own root path; its row once said "walks", D2.1's wording for a walk in place
    (reviewer, 10 December)."""
    walk = dragon_reference["clips"]["Walk"]
    root = walk.root_translation.copy()
    root[:, 1] -= np.linspace(0.0, 2.0, walk.frames)              # forward is -Y on Forge rigs
    travelling = {**dragon_reference, "clips": {**dragon_reference["clips"], "Walk": MotionClip(
        fps=walk.fps, joint_ids=list(walk.joint_ids), rotations=walk.rotations, root_translation=root)}}
    recipe = v3.Recipe("walk_forward", "Walk", loop=True, lead="none", retime=(1.0, 1.0), checks=v3.FALLING)
    target = make_rig("dragon", "L1", seed=101)
    _, params = v3.make_variant(recipe, travelling, target, "dragon", np.random.default_rng(0), {})
    assert params.get("source_travel_h_s", 0) > 0.05, params
    assert "forward" in v3.caption("dragon", recipe, params)
    row = v3._row(Path("."), Path("x.npz"), "", "dragon", "walk_forward", "c", "r", "train", "", params, {})
    assert row["in_place"] is False
    _, still = v3.make_variant(recipe, dragon_reference, target, "dragon", np.random.default_rng(0), {})
    assert "source_travel_h_s" not in still and "forward" not in v3.caption("dragon", recipe, still)


def test_a_landing_counts_toes_by_any_name() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))
    from forge_motion.exam_rules import creature_numbers, creature_rule

    land = {"brief": "x", "rig": "template:dragon", "duration_s": 2.0,
            "root": {"path": "line", "speed_h_s": 1.0, "height_keys": [[0, 1.5], [1.5, 0.0], [2.0, 0.0]]},
            "gait": {"pattern": "flap", "cycle_s": 0.4, "amplitude_deg": 45},
            "poses": [{"t": 0, "pose": "wings_spread"}, {"t": 1.6, "pose": "neutral"}]}
    spec = make_rig("dragon", "L2", seed=11)                    # front_toe_l / back_toe_l: below the feet
    clip, _ = synthesize(parse(land)[0], spec)
    # The clip ends standing on its toes: the lowest foot or toe is on the floor, not a foot 0.05 above it.
    assert creature_numbers(spec, clip)["feet_end_h"] < 0.02
    assert creature_rule(spec, "dragon", "land", clip)["pass"] is True


# --------------------------------------------------------------------------- clean-up passes


def _clip(rotations: np.ndarray) -> MotionClip:
    return MotionClip(fps=30.0, joint_ids=[f"j{k}" for k in range(rotations.shape[1])], rotations=rotations,
                      root_translation=np.zeros((len(rotations), 3)))


def _turn(degrees: float) -> np.ndarray:
    half = np.radians(degrees) / 2
    return np.array([np.sin(half), 0.0, 0.0, np.cos(half)])


def test_a_stray_first_key_is_trimmed_and_a_flip_inside_a_clip_is_eased() -> None:
    frames = np.stack([_turn(2.0 * t) for t in range(30)])[:, None]
    stray = frames.copy()
    stray[0, 0] = _turn(150.0)                                  # a 140-degree pop between frames 0 and 1
    assert R.trim_pops(_clip(stray)).frames == 29
    flip = frames.copy()
    flip[15:, 0] = np.stack([_turn(2.0 * t + 130.0) for t in range(15, 30)])     # a lasting 130-degree jump at 15
    eased = R.repair_pops(_clip(flip))
    assert v3.max_step_deg(_clip(flip)) > 100 and v3.max_step_deg(eased) < 30


def test_a_tail_that_would_go_through_the_ground_is_lifted() -> None:
    from text2model_forge.learn.synth.engine import Builder

    spec = make_rig("dragon", "L3", seed=3)
    tail_ids = [j.joint_id for j in spec.joints if j.joint_id.startswith("tail_")]
    tail = [i for i, j in enumerate(spec.joints) if j.joint_id in tail_ids]
    standing, _ = synthesize(parse({**IDLE, "duration_s": 1.0})[0], spec)

    def drooped(sign: float) -> MotionClip:              # the engine grounds what it makes, so bend the tail directly
        builder = Builder(spec, standing.frames, standing.fps)
        builder.load(standing)
        for joint in tail_ids:
            builder.rotate(joint, "pitch", np.full(standing.frames, sign * 12.0))
        return builder.clip()

    def lowest(c: MotionClip) -> float:
        return float(clip_world(spec, c)[:, tail, 2, 3].min())

    clip = min((drooped(1.0), drooped(-1.0)), key=lowest)
    assert lowest(clip) < 0
    assert lowest(R.lift_tail(spec, clip)) >= 0.009 * body_scale(spec)


def test_a_chained_clip_keeps_its_own_height_unless_it_carries_on_flying() -> None:
    low = MotionClip(fps=30.0, joint_ids=["a"], rotations=np.tile([0, 0, 0, 1.0], (20, 1, 1)),
                     root_translation=np.tile([0.0, 0.0, 1.0], (20, 1)))
    high = MotionClip(fps=30.0, joint_ids=["a"], rotations=np.tile([0, 0, 0, 1.0], (20, 1, 1)),
                      root_translation=np.tile([0.0, 0.0, 1.3], (20, 1)))
    assert abs(v3.chain(low, high).root_translation[-1, 2] - 1.3) < 1e-9
    assert abs(v3.chain(low, high, carry_height=True).root_translation[-1, 2] - 1.0) < 1e-9


def test_an_in_place_walk_travels_at_the_speed_its_stance_feet_slide(dragon_reference) -> None:
    spec = dragon_reference["spec"]
    walk = dragon_reference["clips"]["Walk"]
    # Slide the stance feet backward the way an in-place game walk does: the root moves back, the feet with it.
    root = walk.root_translation.copy()
    root[:, 1] += np.linspace(0.0, 0.6, walk.frames)
    sliding = MotionClip(fps=walk.fps, joint_ids=walk.joint_ids, rotations=walk.rotations, root_translation=root)
    assert v3.stance_speed(spec, sliding, "dragon") > 0.1


def test_a_clip_below_the_ground_is_raised_never_lowered(dragon_reference) -> None:
    spec = dragon_reference["spec"]
    idle = dragon_reference["clips"]["Idle"]
    sunk = v3._clip(idle, idle.rotations, idle.root_translation - np.array([0.0, 0.0, 0.2]))
    raised = v3.lift_to_ground(spec, sunk, "dragon")
    assert clip_world(spec, raised)[:, :, 2, 3].min() == pytest.approx(0.0, abs=1e-6)     # the lowest joint, on the floor
    lifted = v3._clip(idle, idle.rotations, idle.root_translation + np.array([0.0, 0.0, 0.5]))
    assert np.array_equal(v3.lift_to_ground(spec, lifted, "dragon").root_translation, lifted.root_translation)


def _on_the_floor(spec, clip: MotionClip) -> MotionClip:
    """``clip`` moved so its lowest joint touches the floor in every frame."""
    low = clip_world(spec, clip)[:, :, 2, 3].min(axis=1)
    return v3._clip(clip, clip.rotations, clip.root_translation - np.outer(low, [0.0, 0.0, 1.0]))


def test_one_frame_under_the_ground_is_raised_without_lifting_the_rest_of_the_clip(dragon_reference) -> None:
    # Reviewer's board pass, 9 December: a hand pushing through the floor in one frame of a get-up raised the whole
    # clip, so the standing body floated 0.11 h for the rest of it.
    spec = dragon_reference["spec"]
    grounded = _on_the_floor(spec, dragon_reference["clips"]["Idle"])
    root = grounded.root_translation.copy()
    root[10, 2] -= 0.1
    raised = v3.lift_to_ground(spec, v3._clip(grounded, grounded.rotations, root), "dragon")
    low = clip_world(spec, raised)[:, :, 2, 3].min(axis=1)
    assert low.min() > -1e-9                                   # nothing under the ground
    assert np.abs(low[30:]).max() < 1e-9                       # far from the dip, still on the floor
    assert low[10] == pytest.approx(0.0, abs=1e-9)


def test_settling_sets_a_floating_grounded_clip_down(dragon_reference) -> None:
    spec = dragon_reference["spec"]
    grounded = _on_the_floor(spec, dragon_reference["clips"]["Idle"])
    floating = v3._clip(grounded, grounded.rotations, grounded.root_translation + np.array([0.0, 0.0, 0.3]))
    settled = v3.lift_to_ground(spec, floating, "dragon", settle=True)
    assert np.abs(clip_world(spec, settled)[:, :, 2, 3].min(axis=1)).max() < 1e-9


def test_a_tiled_cycle_carries_its_travel_but_not_its_height(dragon_reference) -> None:
    # Reviewer's board pass, 9 December: a gallop cycle ending 0.01 h higher than it began rose 0.17 h in a window.
    walk = dragon_reference["clips"]["Walk"]
    root = walk.root_translation.copy()
    root[:, 0] += np.linspace(0.0, 0.5, walk.frames)          # travels forward
    root[:, 2] += np.linspace(0.0, 0.05, walk.frames)         # and ends a little higher than it starts
    tiled = v3.tile(v3._clip(walk, walk.rotations, root), 4 * walk.frames)
    assert np.ptp(tiled.root_translation[:, 2]) < 0.06        # the height repeats each cycle
    assert tiled.root_translation[-1, 0] > 1.5                # the travel carries on


def _steps(rotations: np.ndarray) -> np.ndarray:
    return np.degrees(2 * np.arccos(np.abs(np.sum(rotations[1:] * rotations[:-1], axis=-1)).clip(0, 1)))


def test_a_knee_snap_after_planting_is_eased_but_a_fast_swing_is_kept() -> None:
    # Board review, 9 December: planting straightened a knee 17 then 43 degrees in two frames, under the 50 degree
    # pop repair. Steady 4 degree steps with that snap in the middle; a second joint swings 30 degrees every frame.
    angles = np.cumsum([4.0] * 40)
    angles[20:] += 17.0
    angles[21:] += 43.0
    fast = np.cumsum([30.0] * 40)
    rotations = np.stack([np.stack([_turn(a) for a in angles]), np.stack([_turn(a) for a in fast])], axis=1)
    clip = _clip(rotations)
    out = R.repair_snaps(clip, ["j0", "j1"])
    assert _steps(out.rotations[:, 0]).max() < 20.0
    assert np.allclose(out.rotations[:, 1], clip.rotations[:, 1])


def test_a_blend_across_a_large_pose_change_turns_no_joint_too_fast() -> None:
    # Board review, 9 December: arms overhead to idle in a 0.3 s fade turned the shoulders 25 degrees a frame.
    a = _clip(np.stack([_turn(150.0)] * 40)[:, None])
    b = _clip(np.stack([_turn(0.0)] * 40)[:, None])
    joined = v3.chain(a, b)
    assert _steps(joined.rotations[:, 0]).max() <= 1.7 * v3.BLEND_DEG_S / 30.0    # smoothstep peaks at 1.5x the mean
    small = v3.chain(_clip(np.stack([_turn(10.0)] * 40)[:, None]), b)
    assert small.frames == 80 - 9                                                  # a small change keeps the 0.3 s fade



def test_a_person_onto_a_person_is_aligned_and_only_a_kaiju_is_moved_rest_relative(monkeypatch) -> None:
    """Rest-relative from 100STYLE's T-pose left a zombie's forward arms hanging on Forge's people (reviewer,
    10 December); the kaiju styles keep it."""
    seen = []

    def fake(clip, source, target, **kw):
        seen.append(kw["relative"])
        return clip, {}

    monkeypatch.setattr(R, "retarget", fake)
    monkeypatch.setattr(R, "ground", lambda target, clip, family, airborne=False: clip)
    monkeypatch.setattr(R, "lift_tail", lambda target, clip: clip)
    monkeypatch.setattr(R, "role_mapping", lambda rig, target: {})
    clip = MotionClip(fps=30.0, joint_ids=["a"], rotations=np.zeros((2, 1, 4)), root_translation=np.zeros((2, 3)))
    reference = {"rig": "100style/human", "spec": None}
    for family in ("humanoid", "kaiju"):
        R.to_rig(reference, clip, make_rig(family, seed=1), family, plant=False)
    assert seen == [False, True]



def test_planting_that_pulls_a_dragged_foot_far_behind_is_not_kept(monkeypatch) -> None:
    """A zombie drags its feet; pinned as contacts they stayed 0.49 h behind the pelvis (reviewer, 10 December). A
    kaiju's long legs move planted feet that far anyway: it keeps planting."""
    clip = MotionClip(fps=30.0, joint_ids=["a"], rotations=np.zeros((2, 1, 4)), root_translation=np.zeros((2, 3)))
    planted = MotionClip(fps=30.0, joint_ids=["a"], rotations=np.zeros((2, 1, 4)), root_translation=np.ones((2, 3)))
    monkeypatch.setattr(R, "retarget", lambda clip, source, target, **kw: (clip, {}))
    monkeypatch.setattr(R, "ground", lambda target, clip, family, airborne=False: clip)
    monkeypatch.setattr(R, "lift_tail", lambda target, clip: clip)
    monkeypatch.setattr(R, "role_mapping", lambda rig, target: {})
    monkeypatch.setattr(R, "detect_contacts", lambda target, clip, feet: None)
    monkeypatch.setattr(R, "plant_contacts", lambda clip, target, feet, contacts: planted)
    reference = {"rig": "mesh2motion/human", "spec": None}
    for family, grown, kept in (("humanoid", 0.4, clip), ("humanoid", 0.05, planted), ("kaiju", 0.4, planted)):
        monkeypatch.setattr(R, "foot_reach", lambda spec, c, feet, g=grown: 0.2 + (g if c is planted else 0.0),
                            raising=False)
        moved, report = R.to_rig(reference, clip, make_rig(family, seed=1), family, plant=True)
        assert moved is kept and report["plant_reach_growth_h"] == pytest.approx(grown)


def test_a_kaiju_driven_by_a_person_keeps_its_own_lean() -> None:
    # Data plan 11D: 100STYLE walks on a kaiju. Aligned bone to bone, the kaiju copied the person's upright spine and
    # its tail hung to the floor; rest-relative, a person standing still leaves the kaiju in its own rest pose.
    person, kaiju = make_rig("humanoid", seed=3), make_rig("kaiju", seed=3)
    R.ROLE_MAPS["test/person"] = {s: j.joint_id for j in person.joints for s in [j.semantic] if s}
    still = MotionClip(fps=30.0, joint_ids=[j.joint_id for j in person.joints],
                       rotations=np.tile([0.0, 0.0, 0.0, 1.0], (2, len(person.joints), 1)), root_translation=np.zeros((2, 3)))
    mapping = R.role_mapping("test/person", kaiju)
    try:
        relative, _ = retarget(still, person, kaiju, mapping=mapping, relative=True)
        aligned, _ = retarget(still, person, kaiju, mapping=mapping)
    finally:
        R.ROLE_MAPS.pop("test/person", None)
    rest = joint_positions(rest_world(kaiju))
    ids = [j.joint_id for j in kaiju.joints]
    spine = [ids.index(j.joint_id) for j in kaiju.joints if j.semantic in ("pelvis", "head")]
    lean = lambda p: float(np.linalg.norm((p[spine[1]] - p[spine[0]])[:2]))          # noqa: E731
    assert abs(lean(joint_positions(clip_world(kaiju, relative))[0]) - lean(rest)) < 1e-6
    assert abs(lean(joint_positions(clip_world(kaiju, aligned))[0]) - lean(rest)) > 0.02   # bent toward the person


def test_the_spider_walk_is_kept_off_rigs_without_an_ankle() -> None:
    # Board review, 9 December: planting an L1 spider's tibia tips splayed every L1 walk flat.
    walk = v3.RECIPES["arthropod"]["walk_forward"]
    assert v3.level_of("arthropod-s112-L1") == "L1" and v3.level_of("humanoid-s104-L2-ogre") == "L2"
    assert "L1" not in walk.levels and set(walk.levels) == {"L2", "L3"}


# --------------------------------------------------------------------------- variants and acceptance


def test_a_variant_fills_one_window_and_is_accepted_by_measurement(dragon_reference, monkeypatch) -> None:
    recipe = v3.Recipe("idle", "Idle", loop=True, lead="none", checks=v3.STANDING)
    target = make_rig("dragon", "L2", seed=101)
    clip, params = v3.make_variant(recipe, dragon_reference, target, "dragon", np.random.default_rng(0), {})
    assert clip.frames == v3.WINDOW and params["reference"] == "test/dragon:Idle"
    ok, reasons, _ = v3.accept(recipe, target, clip, "dragon", params)
    assert ok, reasons
    assert v3.caption("dragon", recipe, params) == "A dragon stands idle."


def test_every_recipe_names_a_taxonomy_action_its_family_has() -> None:
    from text2model_forge.learn.curation import taxonomy as T

    for family, recipes in v3.RECIPES.items():
        for key, recipe in recipes.items():
            assert family in T.ACTIONS[recipe.action].tier, (family, key)
            for source in recipe.sources():
                folder = source.split(":")[0] if ":" in source else v3.REFERENCES[family][0][1]
                assert folder in {f for _, f in v3.REFERENCES[family]}, (family, key, source)


def test_a_written_window_starts_with_its_root_over_the_origin_like_d21(dragon_reference, tmp_path) -> None:
    spec = dragon_reference["spec"]
    walk = dragon_reference["clips"]["Walk"]
    away = v3._clip(walk, walk.rotations, walk.root_translation + np.array([0.7, -1.3, 0.0]))
    path = tmp_path / "w.npz"
    v3._write(path, spec, away, "dragon", "walk_forward", "c", "r", "train", "A dragon walks forward.")
    with np.load(path, allow_pickle=False) as data:
        saved = MotionClip(fps=30.0, joint_ids=[str(j) for j in data["joint_ids"]], rotations=data["rotations"].astype(np.float64),
                           root_translation=data["root_translation"].astype(np.float64))
        transform = data["transform"]
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    before, after = joint_positions(clip_world(spec, away)), joint_positions(clip_world(spec, saved))
    assert np.abs(after[0, root, :2]).max() < 1e-4                      # the verifier's rule (profile_d21.verify)
    assert np.allclose(after - before, after[:1, root:root + 1] - before[:1, root:root + 1], atol=1e-4)  # a move only
    assert np.allclose(transform[:2, 3], -before[0, root, :2], atol=1e-4)


def test_the_action_cap_cuts_train_rows_and_their_files_like_d21(tmp_path) -> None:
    from text2model_forge.learn.curation import profile_d21 as P

    sizes = {"idle": 48, "bite": 48, "eat": 48, "roar": 48, "die": 48, "hit_react": 32, "walk_forward": 31}
    manifest = []
    for action, n in sizes.items():
        for k in range(n + 2):                                   # two val rows each, never cut
            row_id = f"{action}-{k}"
            path = tmp_path / "accepted" / f"{row_id}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x"), path.with_suffix(".json").write_text("{}")
            manifest.append({"row_id": row_id, "take_id": row_id, "action": action, "rig_id": "r",
                             "split": "train" if k < n else "val", "file": f"accepted/{row_id}.npz", "lineage": {"params": {}}})
    rejected: list[dict] = []
    kept = v3.cap_rows(tmp_path, manifest, rejected)
    train = [r for r in kept if r["split"] == "train"]
    shares = {a: sum(r["action"] == a for r in train) for a in sizes}
    assert all(n <= P.ACTION_CAP * len(train) + 1 for n in shares.values())    # the verifier's rule (8.7)
    assert shares["walk_forward"] == 31 and sum(r["split"] == "val" for r in kept) == 14
    assert len(rejected) == len(manifest) - len(kept) > 0
    assert all(not (tmp_path / "accepted" / f"{r['id']}.npz").exists() for r in rejected)
    assert all((tmp_path / r["file"]).exists() for r in kept)


# --------------------------------------------------------------------------- marine (fish), 7 December


@pytest.fixture()
def fish_reference():
    spec = make_rig("marine", "L2", seed=3)
    beat = {"brief": "x", "rig": "template:marine", "duration_s": 2.0, "loop": True,
            "layers": [{"joints": "tail_*", "curve": "sine", "axis": "yaw", "amp_deg": 8, "period_s": 1.0, "lag_per_joint": 0.1}]}
    swim, _ = synthesize(parse(beat)[0], spec)
    hover, _ = synthesize(parse({**beat, "layers": [{**beat["layers"][0], "amp_deg": 2}]})[0], spec)
    hit = synthesize(parse({**beat, "duration_s": 0.8, "loop": False,
                            "layers": [{"joints": "tail_*", "curve": "sine", "axis": "pitch", "amp_deg": 12, "period_s": 0.8}]})[0], spec)[0]
    reference = _self_reference(spec, {"Swim": swim, "Idle": hover, "Hit": hit}, rig="test/fish")
    yield reference
    R.ROLE_MAPS.pop("test/fish", None)


def test_a_body_with_no_feet_takes_its_altitude_from_its_lowest_joint(fish_reference) -> None:
    recipe = v3.Recipe("swim", "Swim", airborne=True, loop=True, travel=(0.5, 0.5), altitude=(0.5, 0.5), lead="none")
    target = make_rig("marine", "L2", seed=101)
    clip, params = v3.make_variant(recipe, fish_reference, target, "marine", np.random.default_rng(0), {})
    lowest = float(joint_positions(clip_world(target, clip))[..., 2].min())
    assert abs(lowest - 0.5 * body_scale(target)) < 0.02 * body_scale(target), (lowest, body_scale(target))


def test_an_airborne_lead_in_hovers_at_the_actions_depth(fish_reference) -> None:
    recipe = v3.Recipe("hit_react", "Hit", airborne=True, altitude=(0.6, 0.6))           # idle before and after it
    target = make_rig("marine", "L2", seed=101)
    clip, params = v3.make_variant(recipe, fish_reference, target, "marine", np.random.default_rng(1), {})
    start = params["action_start_frame"]
    assert start > 15                                                                   # it has a lead-in
    lowest = joint_positions(clip_world(target, clip))[: start - 10, :, 2].min()         # the lead-in, before the blend
    assert lowest > 0.4 * body_scale(target), lowest                                    # hovering at depth, not on the floor


def test_a_clip_that_travels_says_forward_as_d21_captions_do() -> None:
    assert v3.caption("dragon", v3.RECIPES["dragon"]["walk_forward"], {"travel_h_s": 0.3}) == "A dragon walks forward."
    assert v3.caption("dragon", v3.RECIPES["dragon"]["fly_flap"], {"travel_h_s": 2.4}) == \
        "A dragon flies quickly forward, flapping its wings."
    assert v3.caption("dragon", v3.RECIPES["dragon"]["idle"], {}) == "A dragon stands idle."
    assert v3.caption("marine", v3.RECIPES["marine"]["idle"], {}) == "A fish hovers in place."


# --------------------------------------------------------------------------- kaiju, 7 December


@pytest.mark.parametrize("level", ("L1", "L2", "L3"))
def test_every_kaiju_joint_has_a_role_on_mesh2motions_kaiju(level: str) -> None:
    target = make_rig("kaiju", level, seed=5)
    mapping = R.role_mapping("mesh2motion/kaiju", target)
    assert {j.joint_id for j in target.joints} <= set(mapping), sorted({j.joint_id for j in target.joints} - set(mapping))


def test_a_kaiju_says_what_it_is_and_walks_forward() -> None:
    assert v3.caption("kaiju", v3.RECIPES["kaiju"]["walk_forward"], {"travel_h_s": 0.2}) == "A kaiju walks forward."
    assert v3.caption("kaiju", v3.RECIPES["kaiju"]["tail_swing"], {}) == "A kaiju swings its tail."


def test_mesh2motions_human_has_a_bone_for_every_humanoid_role_but_the_face() -> None:
    target = make_rig("humanoid", "L2", seed=5)
    mapping = R.role_mapping("mesh2motion/human", target)
    unmapped = {j.semantic for j in target.joints if j.joint_id not in mapping}
    assert unmapped <= {"jaw", "eye_l", "eye_r"}, sorted(unmapped)



def _treadmill(spec) -> MotionClip:
    """An in-place walk as game walks are made: a travelling walk with its root's ground travel taken out, so the stance
    feet slide back at walking speed."""
    walk, _ = synthesize(parse({**WALK, "root": {"path": "line", "speed_h_s": 0.4}})[0], spec)
    root = walk.root_translation.copy()
    root[:, :2] = root[:1, :2]
    return MotionClip(fps=walk.fps, joint_ids=walk.joint_ids, rotations=walk.rotations, root_translation=root)


def test_a_legged_turn_walks_at_its_walks_own_speed_so_its_feet_stay_planted() -> None:
    # Reviewer, 8 December: the turn fills started from a walk that had already been planted on the rig, so the walk's
    # speed read 0, the body pivoted on the spot and its legs stretched to reach planted feet (or, unplanted, skated).
    source = make_rig("dragon", seed=3)
    dragon_reference = _self_reference(source, {"Walk": _treadmill(source)}, rig="test/treadmill")
    recipe = v3.FILL_RECIPES["dragon"]["turn"]
    assert recipe.turn_walks
    target = make_rig("dragon", seed=101)
    still = v3.stance_speed(target, R.to_rig(dragon_reference, dragon_reference["clips"]["Walk"], target, "dragon",
                                             plant=False)[0], "dragon")
    assert still > 0                                               # the in-place walk is a treadmill
    clip, params = v3.make_variant(recipe, dragon_reference, target, "dragon", np.random.default_rng(3), {})
    assert params["travel_h_s"] == pytest.approx(still / body_scale(target) / params["retime"], rel=0.05)  # retimed walk
    ok, reasons, numbers = v3.accept(recipe, target, clip, "dragon", params)
    assert ok, reasons
    assert numbers["root_range_h"] > 0.1 and numbers["planted_slide_h_s"] < 0.1
    R.ROLE_MAPS.pop("test/treadmill", None)


def test_reference_span_keeps_three_frames_for_a_short_pose() -> None:
    # Reviewer, 8 December: "Bow Pull Hold" is a short still pose; the span after the blend-in had under 3 frames, its
    # body energy was NaN and 6 variants were refused as "0.00x nan the reference".
    pose = _clip(np.tile([0.0, 0.0, 0.0, 1.0], (4, 2, 1)))
    assert v3._reference_span(pose, head=9, tail=0).frames == 4
    long = _clip(np.tile([0.0, 0.0, 0.0, 1.0], (40, 2, 1)))
    assert v3._reference_span(long, head=9, tail=9).frames == 22
    assert "Bow Pull Hold" not in " ".join(v3.RECIPES["humanoid"]["shoot_bow"].sources())


def test_a_run_rejects_a_variant_that_repeats_another_clip_on_the_same_rig(tmp_path, monkeypatch) -> None:
    # 9 December: the data audit found 5 D6 v3 pairs of identical motion (retimes that round to the same frame count, with
    # a tail sway on a rig that has no tail). The second of a pair is not a variant: it is refused with its twin named.
    import json

    spec = make_rig("quadruped", "L1", seed=3)
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (v3.WINDOW, len(spec.joints), 1))
    clip = MotionClip(fps=30.0, joint_ids=[j.joint_id for j in spec.joints], rotations=rotations,
                      root_translation=np.zeros((v3.WINDOW, 3)))
    monkeypatch.setattr(v3, "load_family_references", lambda *a, **k: {})
    monkeypatch.setattr(v3, "rigs_for", lambda *a, **k: [("quadruped-s3-L1", "train", spec)])
    monkeypatch.setattr(v3, "make_variant", lambda *a, **k: (clip, {"recipe": "idle", "reference": "x:y", "style": "neutral"}))
    monkeypatch.setattr(v3, "accept", lambda *a, **k: (True, [], {}))
    summary = v3.run(tmp_path, "quadruped", rigs=1, per_rig=2, recipes={"idle": v3.RECIPES["quadruped"]["idle"]})
    rows = [json.loads(line) for line in (tmp_path / "manifest.jsonl").open(encoding="utf-8")]
    rejected = [json.loads(line) for line in (tmp_path / "rejected.jsonl").open(encoding="utf-8")]
    assert [r["row_id"] for r in rows] == ["quadruped-s3-L1-idle-0"] and summary["accepted"] == 1
    assert rejected[0]["reasons"] == ["same motion as quadruped-s3-L1-idle-0"]
    assert rows[0]["motion_sha256"] == v3.motion_fingerprint(clip)


def test_the_motion_fingerprint_ignores_noise_below_four_decimals_and_sees_real_change() -> None:
    base = _clip(np.tile([0.0, 0.0, 0.0, 1.0], (10, 2, 1)))
    noisy = _clip(base.rotations + 1e-6)
    moved = _clip(np.tile([0.0, 0.1, 0.0, 0.995], (10, 2, 1)))
    assert v3.motion_fingerprint(base) == v3.motion_fingerprint(noisy) != v3.motion_fingerprint(moved)


def test_verify_refuses_two_rows_with_the_same_motion_on_one_rig() -> None:
    from text2model_forge.learn.curation.profile_d21 import duplicate_motion_errors

    rows = [{"row_id": "a", "rig_id": "r1", "motion_sha256": "h"}, {"row_id": "b", "rig_id": "r1", "motion_sha256": "h"},
            {"row_id": "c", "rig_id": "r2", "motion_sha256": "h"}, {"row_id": "d", "rig_id": "r1"}]
    assert duplicate_motion_errors(rows) == ["row b: the same motion as a on rig r1"]


def test_damp_rotations_scales_only_the_pelvis_angle_and_keeps_its_axis() -> None:
    # 9 December: a floating body has no legs, so a punch's pelvis twist only whips its smoke tail. Scaling the pelvis angle
    # (here 60 degrees about z, to 0.3 of that) leaves the arms alone; 1 changes nothing.
    spec = make_rig("floating", "L1", seed=3)
    pelvis = next(i for i, j in enumerate(spec.joints) if j.semantic == "pelvis")
    arm = next(i for i, j in enumerate(spec.joints) if j.semantic == "upper_arm_l")
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (8, len(spec.joints), 1))
    half = np.radians(60.0) / 2
    rotations[:, pelvis] = [0.0, 0.0, np.sin(half), np.cos(half)]
    rotations[:, arm] = [np.sin(0.3), 0.0, 0.0, np.cos(0.3)]
    clip = MotionClip(fps=30.0, joint_ids=[j.joint_id for j in spec.joints], rotations=rotations,
                      root_translation=np.zeros((8, 3)))
    damped = v3.damp_rotations(spec, clip, 0.3)
    angle = lambda q: np.degrees(2 * np.arccos(np.clip(abs(q[3]), 0, 1)))
    assert abs(angle(damped.rotations[0, pelvis]) - 18.0) < 1e-6
    assert np.allclose(damped.rotations[0, pelvis, :2], 0.0) and damped.rotations[0, pelvis, 2] > 0     # still about +z
    assert np.allclose(damped.rotations[:, arm], rotations[:, arm])
    assert np.allclose(v3.damp_rotations(spec, clip, 1.0).rotations, rotations)
    assert v3.RECIPES["floating"]["punch"].damp == 0.3 and v3.RECIPES["floating"]["punch"].short_clip
