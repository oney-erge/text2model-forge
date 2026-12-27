import numpy as np
import pytest
from pydantic import ValidationError

from text2model_forge.articulation.contracts import ArticulationSpec, Joint, MotionProgram
from text2model_forge.articulation.binding import bind_weights
from text2model_forge.articulation.deformation import edge_strain
from text2model_forge.articulation.kinematics import forward_kinematics
from text2model_forge.articulation.topology import contact_region, unintended_connection


def joint(name, parent=None, **changes):
    data = dict(joint_id=name, parent_id=parent, kind="fixed", translation=(0, 0, 0),
                rotation_xyzw=(0, 0, 0, 1), confidence=0.8)
    return Joint(**(data | changes))


def test_rigid_motion_preserves_edges_and_local_stretch_is_detected():
    rest = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0]])
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    rotated = rest @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + [3, 2, 1]
    assert edge_strain(rest, rotated, edges)["edges_over_twice_rest_length"] == 0
    distorted = rest.copy()
    distorted[2] = [1, 4, 0]
    assert edge_strain(rest, distorted, edges)["edges_over_twice_rest_length"] == 2


def test_joint_graph_rejects_cycles_and_bad_axes():
    with pytest.raises(ValidationError, match="unit axis"):
        joint("hinge", kind="revolute", axis=(0, 0, 0), lower=0, upper=1)
    with pytest.raises(ValidationError, match="cycle"):
        ArticulationSpec(source_sha256="a" * 64, family="robot", coordinate_system="z-up",
                         joints=[joint("root"), joint("a", "b"), joint("b", "a")])


def test_rigid_prop_requires_an_existing_joint_owner():
    with pytest.raises(ValidationError, match="owner joint"):
        ArticulationSpec(source_sha256="a" * 64, family="humanoid", coordinate_system="z-up",
                         joints=[joint("root")], parts=[dict(part_id="sword", kind="rigid", confidence=0.5)])


def test_motion_contacts_cannot_exceed_clip_duration():
    with pytest.raises(ValidationError, match="beyond the motion"):
        MotionProgram(rig_sha256="a" * 64, action="walk", duration_seconds=1,
                      contacts=[dict(effector_id="foot", target_id="ground", start_seconds=0, end_seconds=2)])


def test_mesh_bridge_must_go_through_declared_contact():
    part = np.array([True, False, False, False, False])
    body = np.array([False, False, True, False, False])
    grip = np.array([False, True, False, False, False])
    expected_edges = [[0, 1], [1, 2], [0, 3], [2, 4]]
    assert unintended_connection(np.array(expected_edges), part, body, grip) is None
    assert contact_region(np.array(expected_edges), part, body, grip).tolist() == [True, False, False, True, False]
    bridged = np.array(expected_edges + [[3, 4]])
    assert unintended_connection(bridged, part, body, grip) == [0, 3, 4, 2]
    with pytest.raises(ValueError, match="protected body"):
        contact_region(bridged, part, body, grip)


def test_adjacent_regions_cannot_steal_a_rigid_part_or_spread_disallowed_weights():
    weights = bind_weights(
        np.array([[0.9, 0.1, 0], [0.2, 0.8, 0], [0, 0, 1.0]]),
        np.array([[0, 1], [0, 2], [1, 2]]),
        np.array([1, -1, -1]),
        allowed_influences=np.array([[True, True, True], [True, True, False], [False, False, True]]),
    )
    np.testing.assert_array_equal(weights[0], [0, 1, 0])
    np.testing.assert_array_equal(weights[2], [0, 0, 1])
    assert weights[1, 2] == 0
    np.testing.assert_allclose(weights.sum(axis=1), [1, 1, 1])


def test_hinge_forward_kinematics_rotates_child_and_enforces_limits():
    hinge = joint("hinge", "root", kind="revolute", axis=(0, 0, 1), lower=-2, upper=2)
    tip = joint("tip", "hinge", translation=(1, 0, 0))
    spec = ArticulationSpec(source_sha256="a" * 64, family="mechanism", coordinate_system="z-up",
                            joints=[tip, hinge, joint("root")])
    result = forward_kinematics(spec, {"hinge": np.pi / 2})
    np.testing.assert_allclose(result["tip"][:3, 3], [0, 1, 0], atol=1e-8)
    with pytest.raises(ValueError, match="exceeds joint limits"):
        forward_kinematics(spec, {"hinge": 3})


def test_a_hand_follows_its_forearm_from_a_source_without_fingers():
    """A source that rests with its arms out, onto a character whose arms hang: the hand was lowered twice and pointed at the body."""
    from text2model_forge.articulation.motion import MotionClip, clip_world
    from text2model_forge.articulation.retarget import retarget

    def arm(way, *, fingers=False, twist=False):
        joints = [joint("root", semantic="pelvis"), joint("upper", "root", semantic="upper_arm_l", translation=(0.2, 0, 1.4)),
                  joint("lower", "upper", semantic="lower_arm_l", translation=tuple(0.3 * w for w in way))]
        end = tuple(0.25 * w for w in way)
        if twist:                                                       # a helper bone that nothing drives lies between forearm and hand
            joints += [joint("helper", "lower", translation=tuple(0.5 * e for e in end)), joint("hand", "helper", semantic="hand_l", translation=tuple(0.5 * e for e in end))]
        else:
            joints.append(joint("hand", "lower", semantic="hand_l", translation=end))
        if fingers:
            joints.append(joint("finger", "hand", semantic="middle_01_l", translation=tuple(0.1 * w for w in way)))
        joints += [joint("foot", "root", semantic="foot_l", translation=(0.1, 0, 0.1)), joint("toe", "foot", semantic="toe_l", translation=(0, -0.1, -0.05))]
        return ArticulationSpec(source_sha256="a" * 64, family="humanoid", coordinate_system="z-up",
                                joints=[j.model_copy(update={"kind": "ball"}) for j in joints])

    source = arm((1, 0, 0))
    lowered, bent = np.radians(90), np.radians(30)
    turns = np.zeros((2, len(source.joints), 4))
    turns[..., 3] = 1
    turns[:, 1] = [0, np.sin(lowered / 2), 0, np.cos(lowered / 2)]      # the arm from +x down to -z
    turns[1, 3] = [0, 0, np.sin(bent / 2), np.cos(bent / 2)]            # and in the second frame the wrist bends to the side
    clip = MotionClip(fps=30.0, joint_ids=[j.joint_id for j in source.joints], rotations=turns, root_translation=np.zeros((2, 3)), name="arm", source="test")
    for shape in (dict(fingers=True), dict(fingers=True, twist=True)):
        target = arm((0, 0, -1), **shape)
        at = {j.joint_id: n for n, j in enumerate(target.joints)}
        moved, _ = retarget(clip, source, target)
        world = clip_world(target, moved)
        way = lambda a, b, t: (world[t, at[b], :3, 3] - world[t, at[a], :3, 3]) / np.linalg.norm(world[t, at[b], :3, 3] - world[t, at[a], :3, 3])      # noqa: E731, B023
        assert way("lower", "hand", 0) == pytest.approx([0, 0, -1], abs=1e-6)
        assert way("hand", "finger", 0) == pytest.approx([0, 0, -1], abs=1e-6)                        # in line with the forearm, as in the source
        assert float(way("hand", "finger", 1) @ way("lower", "hand", 1)) == pytest.approx(np.cos(bent), abs=1e-6)
        assert world[0, at["toe"], :3, :3] == pytest.approx(np.eye(3), abs=1e-6)                      # a toe stays flat on the floor


@pytest.mark.parametrize("marker", [0.0, 0.02])
def test_the_hips_carry_the_motion_over_and_not_a_marker_on_the_floor(marker):
    """A character that begins with a bone on the floor went a fiftieth of its way (a bone 2 cm up), or as far as a body of another size."""
    from text2model_forge.articulation.motion import MotionClip, clip_world
    from text2model_forge.articulation.retarget import retarget

    def body(size, *, marker=None, spare=False):
        top = [] if marker is None else [joint("marker", translation=(0, 0, marker))]
        hips = (0, 0, size - (marker or 0.0))
        joints = [*top, joint("hips", "marker" if top else None, semantic="pelvis", translation=hips)]
        above = "hips"
        if spare:                                                       # the spine begins with a bone that nothing drives
            joints.append(joint("waist", "hips", translation=(0, 0, 0.1 * size)))
            above = "waist"
        joints.append(joint("chest", above, semantic="chest", translation=(0, 0, 0.3 * size)))
        for side, x in (("l", 0.1), ("r", -0.1)):
            up = 0.05 if spare else -0.05                               # its thighs begin above its hips
            joints += [joint(f"thigh_{side}", "hips", semantic=f"thigh_{side}", translation=(x * size, 0, up * size)),
                       joint(f"foot_{side}", f"thigh_{side}", semantic=f"foot_{side}", translation=(0, 0, -(1 + up) * size))]
        return ArticulationSpec(source_sha256="a" * 64, family="humanoid", coordinate_system="z-up",
                                joints=[j.model_copy(update={"kind": "ball"}) for j in joints])

    source, target = body(1.0), body(2.0, marker=marker, spare=True)
    turns = np.zeros((2, len(source.joints), 4))
    turns[..., 3] = 1
    turns[1, 0] = [0, 0, 1, 0]                                          # half round
    path = np.array([[0.0, 0.0, 0.0], [0.0, -0.6, -0.4]])               # a step ahead and down
    clip = MotionClip(fps=30.0, joint_ids=[j.joint_id for j in source.joints], rotations=turns, root_translation=path, name="turn", source="test")
    moved, report = retarget(clip, source, target)
    at, world = {j.joint_id: n for n, j in enumerate(target.joints)}, clip_world(target, moved)
    assert report["root_scale"] == pytest.approx(2.0)
    assert world[1, at["hips"], :3, 3] == pytest.approx([0.0, -1.2, 1.2], abs=1e-6)
    assert world[0, at["chest"], 2, 3] > world[0, at["hips"], 2, 3]     # not stood on its head by its two thighs
    assert world[1, at["thigh_l"], 0, 3] == pytest.approx(-0.2, abs=1e-6)


@pytest.mark.parametrize("facing", [0.0, 90.0])
def test_the_hips_of_two_standing_people_are_level_wherever_their_centre_lies(facing):
    """26 December: lined up by its bones, a pelvis whose centre lies behind the legs, or under a waist of no length, was tipped by up to
    65 degrees through every motion, under an upright chest. ``facing``: the second person rests turned about the vertical."""
    from text2model_forge.articulation.motion import MotionClip, clip_world
    from text2model_forge.articulation.retarget import retarget

    def person(waist, hip, turned=0.0):
        c, s = np.cos(np.radians(turned)), np.sin(np.radians(turned))
        way = lambda x, y, z: (c * x - s * y, s * x + c * y, z)         # noqa: E731
        joints = [joint("hips", semantic="pelvis", translation=(0, 0, 1)), joint("waist", "hips", semantic="spine_01", translation=way(*waist)),
                  joint("chest", "waist", semantic="chest", translation=(0, 0, 0.3))]
        for side, x in (("l", 0.1), ("r", -0.1)):
            joints += [joint(f"thigh_{side}", "hips", semantic=f"thigh_{side}", translation=way(x, *hip)),
                       joint(f"foot_{side}", f"thigh_{side}", semantic=f"foot_{side}", translation=(0, 0, -0.9))]
        return ArticulationSpec(source_sha256="a" * 64, family="humanoid", coordinate_system="z-up",
                                joints=[j.model_copy(update={"kind": "ball"}) for j in joints])

    lean = np.radians(20)
    for waist, hip in (((0, 0, 0), (-0.05, -0.08)), ((0, -0.12, 0.07), (-0.08, 0.0))):
        source, target = person(waist, hip), person((0, 0, 0.1), (0, 0), facing)
        for a, b in ((source, target), (target, source)):
            turns = np.zeros((2, len(a.joints), 4))
            turns[..., 3] = 1
            across = np.array([1.0, 0, 0]) if a is source else np.array([np.cos(np.radians(facing)), np.sin(np.radians(facing)), 0])
            turns[1, 0] = [*(np.sin(lean / 2) * across), np.cos(lean / 2)]
            clip = MotionClip(fps=30.0, joint_ids=[j.joint_id for j in a.joints], rotations=turns, root_translation=np.zeros((2, 3)), name="lean", source="test")
            up = clip_world(b, retarget(clip, a, b)[0])[:, 0, 2, 2]
            assert np.degrees(np.arccos(np.clip(up, -1, 1))) == pytest.approx([0.0, 20.0], abs=0.01)


@pytest.mark.parametrize("turned", [0.0, 90.0, 180.0])
def test_a_knee_without_a_hinge_bends_the_way_it_is_posed(turned: float) -> None:
    """26 December: a person's own skeleton names no knee hinge. Bent about the bone's own x, whichever way came first, a sitting person's
    level thighs were turned straight down as soon as a foot was planted. ``turned``: how the knee's own axes lie about its bone."""
    from text2model_forge.articulation.ik import plant_contacts
    from text2model_forge.articulation.motion import MotionClip, clip_world, quat_multiply, quat_to_matrix
    from text2model_forge.learn.synth.rigs import make_rig

    rig = make_rig("humanoid", seed=4)
    half = np.radians(turned) / 2
    about_bone = np.array([0.0, 0.0, np.sin(half), np.cos(half)])
    back = quat_to_matrix(about_bone).T
    knees = {j.joint_id for j in rig.joints if j.semantic in ("calf_l", "calf_r")}
    joints = []
    for joint in rig.joints:
        change = {}
        if joint.joint_id in knees:
            change = {"kind": "ball", "axis": None, "lower": None, "upper": None,
                      "rotation_xyzw": tuple(quat_multiply(np.array(joint.rotation_xyzw), about_bone))}
        elif joint.parent_id in knees:
            inverse = about_bone * [-1.0, -1.0, -1.0, 1.0]
            change = {"translation": tuple(back @ np.array(joint.translation)), "rotation_xyzw": tuple(quat_multiply(inverse, np.array(joint.rotation_xyzw)))}
        joints.append(joint.model_copy(update=change))
    spec = rig.model_copy(update={"joints": joints})
    at = {j.semantic: n for n, j in enumerate(spec.joints)}

    frames, bend = 40, np.radians(85.0) / 2
    clip = MotionClip.rest(spec, frames)
    clip.root_translation[:, 1] = np.linspace(-0.03, 0.03, frames)                       # the feet slide, so a plant has something to do
    for side in "lr":
        clip.rotations[:, at[f"thigh_{side}"]] = [np.sin(bend), 0.0, 0.0, np.cos(bend)]
        clip.rotations[:, at[f"calf_{side}"]] = [*(back @ [-np.sin(bend), 0.0, 0.0]), np.cos(bend)]
    feet = [spec.joints[at[f"foot_{side}"]].joint_id for side in "lr"]
    planted = plant_contacts(clip, spec, feet, np.ones((frames, 2), dtype=bool), loop=False)
    before, after = (clip_world(spec, c)[..., :3, 3] for c in (clip, planted))
    for side in "lr":
        thigh = [p[:, at[f"calf_{side}"]] - p[:, at[f"thigh_{side}"]] for p in (before, after)]
        same = (thigh[0] * thigh[1]).sum(axis=1) / np.linalg.norm(thigh[0], axis=1) / np.linalg.norm(thigh[1], axis=1)
        assert np.degrees(np.arccos(same.clip(-1, 1))).max() < 10.0
        assert np.ptp(after[:, at[f"foot_{side}"], 1]) < 0.2 * np.ptp(before[:, at[f"foot_{side}"], 1])          # and the foot is held
