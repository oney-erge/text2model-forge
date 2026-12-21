"""A socket can move rigidly while the wrist folds to the belt or a blade clips the torso."""

import hashlib

import numpy as np
import pytest
import trimesh

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat
from text2model_forge.asset_language.grasp import close_grip_hand
from text2model_forge.asset_language.hand_fit import align_free_hands, align_grip_hand, audit_grip, fit_grip
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.props import attach_prop, construct_socket_donor, replace_prop
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.rigid_shapes import make_prop
from text2model_forge.asset_language.skin_import import bind_skin
from text2model_forge.asset_language.syntax import parse, parse_patch
from text2model_forge.asset_language.transfer import append_motion


def _fixture(side="r", fingers=False, spread=1.0):
    program = parse(f'''asset 1 march "Walk with a staff"
part body skin - - armour reference
part weapon rigid_held body hand_{side} staff brass
phase step walk body 1 1 "Walk"''')
    sign = -1 if side == "r" else 1

    def ellipsoid(center, radii):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        vertices = mesh.vertices * radii + center
        if center[0]:
            vertices[:, 1] *= spread
        mesh.vertices = vertices @ BASIS
        return mesh

    if fingers:
        hand = [ellipsoid((sign * .36, 0, .955), (.025, .05, .039)),
                ellipsoid((sign * .304, -.045, .941), (.011, .011, .047))]
        hand.extend(ellipsoid((sign * .36, y, .875), (.018, .010, .050))
                    for y in (-.036, -.012, .012, .036))
    else:
        hand = [ellipsoid((sign * .36, 0, .92), (.04, .03, .075))]
    mesh = trimesh.util.concatenate([ellipsoid((0, 0, .9), (.20, .16, .9)), *hand])
    source = mesh.export(file_type="glb")

    def joint(name, parent, xyz, kind="ball", **kwargs):
        return Joint(joint_id=name, parent_id=parent, kind=kind, confidence=1,
                     translation=xyz, rotation_xyzw=(0, 0, 0, 1), **kwargs)

    rig = ArticulationSpec(
        family="humanoid", coordinate_system="right-handed z-up metres, front -y",
        source_sha256=hashlib.sha256(source).hexdigest(),
        joints=[
            joint("pelvis", None, (0, 0, .9)),
            joint("chest", "pelvis", (0, 0, .4)),
            joint(f"lower_arm_{side}", "chest", (sign * .36, 0, 0), "revolute",
                  axis=(-1, 0, 0), lower=0, upper=2.4),
            joint(f"hand_{side}", f"lower_arm_{side}", (0, 0, -.3)),
            joint(f"palm_end_{side}", f"hand_{side}", (0, 0, -.32)),
        ],
    )
    skinned, _ = bind_skin(source, rig, method="proximity")
    clip = MotionClip.rest(rig, frames=31, fps=30)
    clip.rotations[:, 2] = axis_angle_to_quat([-1, 0, 0], np.radians(72))
    clip.rotations[:, -2] = axis_angle_to_quat([0, sign, 0], np.radians(80))
    return program, skinned, rig, clip


@pytest.mark.parametrize("side", ["l","r"])
def test_free_wrist_neutral_follows_the_scan_in_a_rotated_joint_frame(side):
    from text2model_forge.articulation.motion import clip_world, quat_to_matrix
    from text2model_forge.asset_language.hand_fit import _body_triangles, _palm, free_wrist_frame

    _, source, rig, _ = _fixture(side)
    wrist = rig.joint("hand_"+side)
    wrist.rotation_xyzw = tuple(axis_angle_to_quat([0,1,0], .38))
    palm = _palm(rig, wrist.joint_id, *_body_triangles(source, rig)[:3])
    palm.direction = quat_to_matrix(axis_angle_to_quat([1,0,0], .56)) @ palm.forearm
    clip = MotionClip.rest(rig, frames=31, fps=30)
    clip.rotations[:,palm.hand] = axis_angle_to_quat([1,0,0], np.linspace(0,.13,clip.frames))
    before = clip_world(rig, clip)
    corrected, evidence = free_wrist_frame(rig, clip, palm)
    after = clip_world(rig, corrected)
    assert evidence["bind_bend_deg"] == pytest.approx(np.degrees(.56))
    np.testing.assert_allclose(before[:,palm.hand,:3,3], after[:,palm.hand,:3,3])
    assert palm.bend(after)[0] < .01 and 5 < palm.bend(after)[-1] < 8
    assert palm.bend(before)[0] > 30


def test_uv_islands_at_the_cuff_cannot_move_a_palm_or_its_wrist():
    from text2model_forge.asset_language.hand_fit import _body_triangles, _palm

    _, source, rig, _ = _fixture()
    points, joints, weights, _ = _body_triangles(source, rig)
    expected = _palm(rig, "hand_r", points, joints, weights)
    cuff = np.flatnonzero((expected.strength >= .65) & (points[:, 2] > .98))
    assert cuff.size
    order = np.r_[np.arange(len(points)), np.repeat(cuff, 60)]
    actual = _palm(rig, "hand_r", points[order], joints[order], weights[order])
    np.testing.assert_allclose(actual.direction, expected.direction)
    np.testing.assert_allclose(actual.center, expected.center)
    np.testing.assert_array_equal(actual.strength, expected.strength[order])


@pytest.mark.parametrize("side", ["r", "l"])
def test_wide_hand_curls_along_wrist_direction(side):
    # On a splayed hand a second PCA mistakes knuckle width for finger length.
    program, skinned, rig, clip = _fixture(side, fingers=True, spread=1.8)
    part = program.parts[-1]
    aligned, _ = align_grip_hand(skinned, rig, clip, part.socket)
    _, _, closure = close_grip_hand(skinned, rig, aligned, part, program)
    assert closure["finger_branches"] >= 3
    assert closure["finger_closure"] != "unverified"
    frame = closure["grip_frame"]
    assert abs(np.dot(frame["hand_axis"], frame["shaft"])) < 1e-6
    assert frame["hand_axis"][2] < -.95


def test_refuse_to_copy_a_folded_hand_into_a_new_sword():
    program, skinned, rig, clip = _fixture()
    animated, _ = append_motion(program, skinned, rig, clip)
    old, _ = attach_prop(program, animated, make_prop("staff", 1.44), "weapon")
    patch = parse_patch(f"from {program.revision}\nshape weapon sword")
    edited = apply(program, patch)
    donor = construct_socket_donor(edited, old, "weapon")
    with pytest.raises(ValueError, match="wrist"):
        replace_prop(program, patch, old, donor, edited, "weapon")


@pytest.mark.parametrize("side", ["r", "l"])
def test_recover_a_folded_wrist_and_screen_the_actual_surface(side):
    program, skinned, rig, clip = _fixture(side)
    part = program.parts[-1]
    aligned, report = align_grip_hand(skinned, rig, clip, part.socket)
    assert report["original_max_wrist_bend_deg"] > 75
    assert report["max_wrist_bend_deg"] < 1
    assert np.array_equal(clip.root_translation, aligned.root_translation)
    unchanged, _, closure = close_grip_hand(skinned, rig, aligned, part, program)
    assert unchanged == skinned
    assert closure["finger_branches"] < 3
    assert closure["finger_closure"] == "unverified"
    animated, _ = append_motion(program, skinned, rig, aligned)
    donor = make_prop("staff", 1.44)
    with pytest.raises(ValueError, match="no measured finger grasp"):
        fit_grip(program, animated, part, donor=donor)
    broken, _ = attach_prop(program, animated, donor, part.id, offset=[.18, 0, 0])
    assert "shaft misses measured palm" in audit_grip(program, broken, part)["reasons"]
    patch = parse_patch(f"from {program.revision}\nshape weapon sword")
    edited = apply(program, patch)
    swap = construct_socket_donor(edited, broken, "weapon")
    with pytest.raises(ValueError, match="no measured finger grasp"):
        replace_prop(program, patch, broken, swap, edited, "weapon")


def test_unarmed_correction_preserves_elbows_and_neutral_wrist():
    _, skinned, rig, clip = _fixture()
    corrected, hands = align_free_hands(skinned, rig, clip)
    assert hands["hand_r"]["corrected"]
    assert hands["hand_r"]["max_wrist_bend_deg"] < 1
    np.testing.assert_allclose(clip.rotations[:, :3], corrected.rotations[:, :3])
    again, hands = align_free_hands(skinned, rig, corrected)
    assert not hands["hand_r"]["corrected"]
    np.testing.assert_allclose(corrected.rotations, again.rotations)


@pytest.mark.parametrize("side", ["r", "l"])
def test_bend_separated_fingers_and_recheck_a_sword_swap(side):
    program, skinned, rig, clip = _fixture(side, fingers=True)
    part = program.parts[-1]
    aligned, _ = align_grip_hand(skinned, rig, clip, part.socket)
    posed, motion, report = close_grip_hand(skinned, rig, aligned, part, program)
    assert report["finger_branches"] == 4
    assert report["finger_closure"] == "surface curl, review required"
    assert report["finger_edge_strain_p99"] < .35
    animated, _ = append_motion(program, posed, rig, motion)
    donor = make_prop("staff", 1.44)
    offset, rotation, _ = fit_grip(program, animated, part, donor=donor)
    held, _ = attach_prop(program, animated, donor, part.id, offset=offset, rotation=rotation)
    assert audit_grip(program, held, part)["passed"]
    patch = parse_patch(f"from {program.revision}\nshape weapon sword")
    edited = apply(program, patch)
    swap = construct_socket_donor(edited, held, "weapon")
    asset, receipt = replace_prop(program, patch, held, swap, edited, "weapon")
    assert receipt["original_animation_preserved"]
    assert receipt["grip_fit"]["min_contact_sectors_of_12"] >= 8
    assert audit_grip(edited, asset, edited.parts[-1])["passed"]
    below_floor = motion.root_translation.copy()
    below_floor[9, 2] -= 1
    motion.root_translation = below_floor
    low, _ = append_motion(program, posed, rig, motion)
    with pytest.raises(ValueError, match="below floor"):
        fit_grip(program, low, part, donor=donor)
