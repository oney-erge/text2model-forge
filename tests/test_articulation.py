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
