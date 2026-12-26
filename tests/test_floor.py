"""Toes and bodies stay out of the floor (24 December: 21% of the release's clips of people had the toes in it)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import deliver, floor  # noqa: E402
from forge_motion.check import check, in_the_air, no_body_part  # noqa: E402
from forge_motion.floor import above_the_floor, down_to_the_floor  # noqa: E402
from text2model_forge.articulation.ik import plant_contacts  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, rest_world, standing_height  # noqa: E402
from text2model_forge.learn.synth.judge import body_scale  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

MADE_UP = make_rig("humanoid", "L2", seed=0)                                          # its toes are right under the ankles
SPEC = MADE_UP.model_copy(update={"joints": [j.model_copy(update={"translation": (j.translation[0], -0.14, j.translation[2])})
                                             if j.semantic in ("toe_l", "toe_r") else j for j in MADE_UP.joints]})
AT = {j.semantic: n for n, j in enumerate(SPEC.joints) if j.semantic}
FLOOR, HEIGHT = rest_world(SPEC)[:, 2, 3].min(), standing_height(SPEC)


def _nod(part, angle):
    """Turns of ``part`` about the body's side-to-side axis (positive: what lies in front goes down), in the bone's own frame."""
    rest, angle = rest_world(SPEC), np.asarray(angle)
    ahead = (rest[AT["toe_l"], :3, 3] - rest[AT["foot_l"], :3, 3]) * [1, 1, 0]
    axis = rest[AT[part], :3, :3].T @ (np.cross([0, 0, 1], ahead) / np.linalg.norm(ahead))
    return np.concatenate([np.sin(angle / 2)[:, None] * axis, np.cos(angle / 2)[:, None]], axis=1)


def _clip(turns: dict, drop=0.0) -> MotionClip:
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (90, len(SPEC.joints), 1))
    for part, quats in turns.items():
        rotations[:, AT[part]] = quats
    travel = np.zeros((90, 3))
    travel[:, 2] = -np.asarray(drop) * HEIGHT
    return MotionClip(fps=30, joint_ids=[j.joint_id for j in SPEC.joints], rotations=rotations, root_translation=travel)


def _height(clip, part):
    return (clip_world(SPEC, clip)[:, AT[part], 2, 3] - FLOOR) / HEIGHT


def _fastest(clip):
    q = clip.rotations
    return np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(-1)), 0, 1))).max()


def test_toes_that_dip_are_laid_on_the_floor_and_nothing_else_moves():
    dips = _clip({"foot_l": _nod("foot_l", 0.6 * np.sin(np.linspace(0, np.pi, 90)) ** 2)})
    assert _height(dips, "toe_l").min() < -0.03
    laid = above_the_floor(SPEC, dips)
    assert _height(laid, "toe_l").min() > -0.02
    before, after = clip_world(SPEC, dips)[..., :3, 3], clip_world(SPEC, laid)[..., :3, 3]
    still = [n for n, j in enumerate(SPEC.joints) if n != AT["toe_l"] and j.parent_id != SPEC.joints[AT["toe_l"]].joint_id]
    assert np.abs(before[:, still] - after[:, still]).max() < 1e-9
    assert _fastest(laid) < _fastest(dips) + 6.0                                     # it comes and goes gradually
    assert np.allclose(laid.rotations[[0, -1]], dips.rotations[[0, -1]], atol=1e-3)


def test_a_foot_whose_toes_point_down_past_the_vertical_is_turned_one_way():
    # The toes of a kneeling foot swing through straight down: raised one frame and laid back the next, it flipped by up to 180 degrees.
    foot = rest_world(SPEC)[AT["toe_l"], :3, 3] - rest_world(SPEC)[AT["foot_l"], :3, 3]
    down = np.pi / 2 - np.arctan2(-foot[2], np.hypot(foot[0], foot[1]))
    past = _clip({"foot_l": _nod("foot_l", down + 0.35 * np.sin(np.linspace(0, 6 * np.pi, 90)))}, np.full(90, -0.02))
    assert _height(past, "toe_l").min() < -0.02
    done = above_the_floor(SPEC, past)
    assert _height(done, "toe_l").min() > -0.015 and _fastest(done) < _fastest(past) + 8.0


def test_a_body_a_little_too_low_is_lifted_and_a_broken_one_is_left_to_the_checker():
    low = _clip({}, 0.15 * np.hanning(90))
    lifted = above_the_floor(SPEC, low)
    assert _height(low, "foot_l").min() < -0.07 and min(_height(lifted, part).min() for part in AT) > -0.03
    assert np.abs(np.diff(lifted.root_translation[:, 2], n=2)).max() < 0.001 * HEIGHT         # it comes and goes without a kink
    # Legs up in the air and the hips far under the floor: lifted, it would be a sitter balancing on nothing.
    seated = _clip({f"thigh_{side}": _nod(f"thigh_{side}", np.full(90, -1.9)) for side in "lr"})
    broken = _clip({f"thigh_{side}": _nod(f"thigh_{side}", np.full(90, -1.9)) for side in "lr"}, _height(seated, "pelvis").min() + 0.3 * np.hanning(90))
    assert above_the_floor(SPEC, broken) is broken
    assert "through the floor" in {fault["fault"] for fault in check(SPEC, broken, "fall")["faults"]}


def test_a_sound_pose_at_a_wrong_height_is_lifted_however_deep():
    sunk = _clip({}, 0.5 * np.hanning(90))                             # upright, but half a body height down with its feet: no pose is broken
    assert "through the floor" in {fault["fault"] for fault in check(SPEC, sunk, "idle")["faults"]}
    lifted = above_the_floor(SPEC, sunk)
    assert min(_height(lifted, part).min() for part in AT) > -0.03
    assert "through the floor" not in {fault["fault"] for fault in check(SPEC, lifted, "idle")["faults"]}


def test_a_toe_under_the_ankle_is_no_foot_to_tilt():
    under = MotionClip.rest(MADE_UP, frames=60)
    under.root_translation[:, 2] -= 0.08 * HEIGHT
    lifted = above_the_floor(MADE_UP, under)
    assert np.allclose(lifted.rotations, under.rotations) and (lifted.root_translation[:, 2] > under.root_translation[:, 2] + 0.04).all()


def test_a_clip_above_the_floor_and_a_body_without_a_floor_come_back_as_they_are():
    stands = _clip({})
    assert above_the_floor(SPEC, stands) is stands
    fish = make_rig("marine", seed=2)
    under = MotionClip.rest(fish, frames=30)
    under.root_translation[:, 2] -= 0.5
    assert above_the_floor(fish, under) is under


def test_a_point_that_a_knee_is_aimed_at_is_no_body_part():
    """26 December: a kneeling woman hovered. Her rig has such a point on its root bone; it went under the floor and lifted her."""
    root = next(j for j in SPEC.joints if j.parent_id is None)
    mark = root.model_copy(update={"joint_id": "mark", "semantic": None, "translation": (0.0, 0.0, 0.0)})
    aim = mark.model_copy(update={"joint_id": "aim", "parent_id": "mark", "translation": (0.1, -0.5, FLOOR + 0.1 * HEIGHT)})
    tip = aim.model_copy(update={"joint_id": "aim_tip", "parent_id": "aim", "translation": (0.0, 0.0, 0.4 * HEIGHT)})
    tail = aim.model_copy(update={"joint_id": "tail", "parent_id": root.joint_id, "translation": (0.0, 0.3, 0.0)})
    joints = [mark, *(j.model_copy(update={"parent_id": "mark"}) if j is root else j for j in SPEC.joints), aim, tip, tail]
    rig = SPEC.model_copy(update={"joints": joints})
    ids = [j.joint_id for j in joints]
    assert {ids[n] for n in no_body_part(rig)} == {"mark", "aim", "aim_tip"} and no_body_part(SPEC) == set()         # a tail hangs on the body: it is one
    clip = MotionClip.rest(rig, 60)
    clip.rotations[:, ids.index("aim")] = axis_angle_to_quat(np.tile([1.0, 0.0, 0.0], (60, 1)), np.linspace(0, np.pi, 60))
    assert clip_world(rig, clip)[-1, ids.index("aim_tip"), 2, 3] < FLOOR - 0.25 * HEIGHT
    assert above_the_floor(rig, clip) is clip
    assert "through the floor" not in {fault["fault"] for fault in check(rig, clip, "idle")["faults"]}


@pytest.mark.parametrize("fingers_on", ["hand", "lower_arm"])
@pytest.mark.parametrize("longer", [2.35, 2.75])
def test_a_hand_under_the_floor_is_raised_by_its_arm_and_the_body_stays_down(fingers_on, longer):
    """26 December: an orc whose fingers reach the ground was lifted by them and walked 5% of its height above it. Its fingers hang on the
    forearm, not on a hand; and bent down to pick something up, its hand was 0.4 of its height under the floor and left there."""
    ids = {part: SPEC.joints[AT[part]].joint_id for part in AT}
    joints = [j.model_copy(update={"translation": tuple(longer * np.array(j.translation))}) if j.semantic and j.semantic[:-2] in ("lower_arm", "hand") else j
              for j in SPEC.joints]
    for side in "lr":
        hand = joints[AT[f"hand_{side}"]]
        joints.append(hand.model_copy(update={"joint_id": f"finger_{side}", "semantic": f"middle_01_{side}", "parent_id": ids[f"{fingers_on}_{side}"],
                                              "translation": tuple(np.array(hand.translation) * (1.1 if fingers_on == "lower_arm" else 0.1))}))
    ape = SPEC.model_copy(update={"joints": joints})
    clip = MotionClip.rest(ape, 90)
    for side in "lr":                                                                            # the arm is let down until it hangs
        world = clip_world(ape, clip)[0]
        along = world[AT[f"hand_{side}"], :3, 3] - world[AT[f"upper_arm_{side}"], :3, 3]
        axis = np.cross(along, [0.0, 0.0, -1.0])
        turn = np.arctan2(np.linalg.norm(axis), -along[2]) * np.sin(np.linspace(0, np.pi, 90)) ** 2
        clip.rotations[:, AT[f"upper_arm_{side}"]] = axis_angle_to_quat(np.tile(world[AT[f"upper_arm_{side}"], :3, :3].T @ axis / np.linalg.norm(axis), (90, 1)), turn)
    held, others = [n for n, j in enumerate(joints) if "hand" in (j.semantic or "") or "middle" in (j.semantic or "")], [AT["foot_l"], AT["foot_r"], AT["head"]]
    low = lambda c: float(clip_world(ape, c)[:, held, 2, 3].min() - rest_world(ape)[:, 2, 3].min()) / HEIGHT                 # noqa: E731
    assert low(clip) < (-floor.APART_H if longer > 2.5 else -0.03)
    raised = above_the_floor(ape, clip)
    assert low(raised) > -0.025 and np.array_equal(raised.root_translation, clip.root_translation)
    assert np.abs(clip_world(ape, raised)[:, others, :3, 3] - clip_world(ape, clip)[:, others, :3, 3]).max() < 1e-9
    assert _fastest(raised) < _fastest(clip) + 8.0                                                    # it comes and goes gradually
    lower = MotionClip(fps=30, joint_ids=clip.joint_ids, rotations=clip.rotations, root_translation=clip.root_translation - [0.0, 0.0, 0.12 * HEIGHT])
    lifted = above_the_floor(ape, lower).root_translation[:, 2] - lower.root_translation[:, 2]
    assert 0.02 * HEIGHT < lifted.max() < 0.12 * HEIGHT and np.ptp(lifted) < 1e-3 * HEIGHT          # its feet are too deep: lifted by them, not by the hands


@pytest.mark.parametrize("family", ["quadruped", "arthropod", "serpent"])
def test_a_creature_is_lifted_as_a_whole_and_no_paw_is_tilted(family):
    creature = make_rig(family, seed=2)
    under = MotionClip.rest(creature, frames=60)
    under.root_translation[:, 2] -= 0.4 * body_scale(creature)
    lifted = above_the_floor(creature, under)
    low = clip_world(creature, lifted)[..., 2, 3].min() - rest_world(creature)[:, 2, 3].min()
    assert low > -0.021 * body_scale(creature) and np.array_equal(lifted.rotations, under.rotations)
    if family != "serpent":
        assert "through the floor" in {fault["fault"] for fault in check(creature, under, "idle")["faults"]}


@pytest.mark.parametrize("action, kept", [("crouch", True), ("swim", False)])
def test_delivery_keeps_the_toes_out_of_the_floor(monkeypatch, action, kept):
    seen = []
    monkeypatch.setattr(floor, "above_the_floor", lambda spec, clip: seen.append(1) or clip)
    deliver.finish_for_delivery(SPEC, action, _clip({}))
    assert bool(seen) is kept


def _held_up(spec, by: float, start: int, end: int, frames: int = 90) -> MotionClip:
    """A standing person who is ``by`` body heights up in the air from ``start`` to ``end``, with half a second on either side to get there."""
    clip = MotionClip.rest(spec, frames)
    clip.fps = 30.0
    t = np.arange(frames)
    clip.root_translation[:, 2] = by * standing_height(spec) * np.clip(np.minimum((t - start) / 6 + 1, (end - t) / 6 + 1), 0, 1)
    return clip


def test_a_body_that_hangs_in_the_air_is_named_and_let_down_and_a_jump_is_left_alone():
    spec = make_rig("humanoid", seed=4)
    named = lambda clip, action=None: [f["fault"] for f in check(spec, clip, action)["faults"] if f["fault"] == "hangs in the air"]      # noqa: E731
    over = lambda clip: in_the_air(spec, clip_world(spec, clip)[..., 2, 3])      # noqa: E731
    hangs, leap, hovers = _held_up(spec, 0.5, 30, 48), _held_up(spec, 0.5, 42, 45), _held_up(spec, 0.06, 20, 70)
    assert named(hangs) == ["hangs in the air"] and not named(leap) and not named(hovers)
    assert not named(hangs, "climb") and not named(hangs, "jump") and named(_held_up(spec, 0.5, 20, 60), "jump")
    down = down_to_the_floor(spec, hangs)
    assert not named(down) and -0.005 < over(down).min() and over(down).max() < 0.1
    assert np.abs(np.diff(down.root_translation[:, 2])).max() < 0.1 * standing_height(spec)
    for clip, action in ((leap, None), (hovers, None), (hangs, "climb"), (hangs, "jump")):
        assert down_to_the_floor(spec, clip, action) is clip


def test_a_recording_stands_on_the_floor_of_a_body_that_is_centred_on_its_hips():
    from forge_motion.manifest import retarget_window

    source, target = make_rig("humanoid", seed=3), make_rig("humanoid", seed=8)
    root = next(joint for joint in target.joints if joint.parent_id is None)
    sunk = target.model_copy(update={"joints": [j.model_copy(update={"translation": (j.translation[0], j.translation[1], j.translation[2] - 0.7)}) if j is root else j
                                                for j in target.joints]})
    clip = MotionClip.rest(source, 60)
    clip.fps = 30.0
    for body in (target, sunk):
        moved, report = retarget_window(source, clip, body, by_leg=True)
        assert moved is not None, report["reasons"]
        assert np.abs(in_the_air(body, clip_world(body, moved)[..., 2, 3])).max() < 0.01


def test_a_clip_that_is_planted_afterwards_is_handed_over_with_the_reasons_the_gate_would_refuse_it_for():
    """A walk made on a known body was refused on four characters for feet that slide, before the planting had run (24 December)."""
    from forge_motion.manifest import retarget_window

    from forge_motion import manifest

    source, target = make_rig("humanoid", seed=3), make_rig("humanoid", seed=8)
    clip = MotionClip.rest(source, 60)
    clip.fps = 30.0
    measured = manifest._motion_summary
    manifest._motion_summary = lambda spec, moved: {**measured(spec, moved), **({"slide_p95": 2.0} if spec is target else {})}      # its feet slide there
    try:
        refused, report = retarget_window(source, clip, target, by_leg=True)
        kept, same = retarget_window(source, clip, target, by_leg=True, gate=False)
    finally:
        manifest._motion_summary = measured
    assert refused is None and report["reasons"] and kept is not None and same["reasons"] == report["reasons"]


def _travels(spec, distance: float, frames: int = 90) -> MotionClip:
    """One pose carried forward: every joint moves with the root."""
    turns = np.tile([0.0, 0.0, 0.0, 1.0], (frames, len(spec.joints), 1))
    for part, angle in (("calf_r", 45), ("thigh_r", -25)):                     # slack in the leg, or nothing could be pulled
        joint = spec.joint(part)
        turns[:, spec.joints.index(joint)] = axis_angle_to_quat(np.asarray(joint.axis, float)[None], np.radians([float(angle)]))
    path = np.zeros((frames, 3))
    path[:, 0] = np.linspace(0.0, distance, frames)
    return MotionClip(fps=30.0, joint_ids=[j.joint_id for j in spec.joints], rotations=turns, root_translation=path)


def _pulled(spec, clip, planted) -> float:
    foot = [j.joint_id for j in spec.joints].index("foot_r")
    return float(np.linalg.norm((clip_world(spec, planted) - clip_world(spec, clip))[:, foot, :2, 3], axis=1).max())


def test_a_foot_that_goes_along_slowly_is_not_held_in_one_place():
    """Low and slow all the way reads as one contact. It was held where its middle was, and the body walked away from it."""
    spec = make_rig("humanoid", seed=4)
    high = body_scale(spec)
    clip = _travels(spec, 0.6 * high)
    assert _pulled(spec, clip, plant_contacts(clip, spec, ["foot_r"], loop=False)) < 0.1 * high
    told = plant_contacts(clip, spec, ["foot_r"], np.ones((clip.frames, 1), bool), loop=False)
    assert _pulled(spec, clip, told) > 0.2 * high                      # what is told is held as told


def test_the_two_ends_of_a_walk_that_goes_somewhere_are_not_one_stand():
    """A loop's last and first contact were one, held at one point: a walk stretched both legs out at its ends."""
    spec = make_rig("humanoid", seed=4)
    high = body_scale(spec)
    clip = _travels(spec, 0.3 * high)
    contacts = np.zeros((clip.frames, 1), bool)
    contacts[:12] = contacts[-12:] = True
    assert _pulled(spec, clip, plant_contacts(clip, spec, ["foot_r"], contacts, loop=True)) < 0.05 * high
