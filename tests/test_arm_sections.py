"""Cross-sectional constraints and signed area on the moving arm."""
import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, rest_world
from text2model_forge.articulation.synthetic import toy_warrior
from text2model_forge.asset_language.arm_sections import measure
from text2model_forge.asset_language.weapon_weights import (
    _diameters, _fold_penalty, _preserve_volume, _surface_orientation,
)

pytest.importorskip("scipy")


@pytest.mark.parametrize("scale", [.01, 1., 10.])
def test_diameters_require_opposing_evidence_at_the_same_bone_station(scale):
    origin = np.array([1., 2., -1.])
    axis = np.array([0., 1., 0.])*scale
    points = origin + scale*np.array([
        [.1, .4, 0.], [-.1, .4, 0.], [.09, .8, 0.],
        [-.1, .8, 0.], [0., .4, .1], [0., .7, -.1],
    ])
    depth = (points-origin)@axis/(axis@axis)
    support = np.array([1., 1., 1., 0., 1., 1.])
    left, right, width = _diameters(points, origin, axis, depth, support)
    np.testing.assert_array_equal(left, [0, 1])
    np.testing.assert_array_equal(right, [1, 0])
    np.testing.assert_allclose(width, .2*scale)
    assert not len(_diameters(points, origin, axis, depth, np.zeros(6))[0])


def test_orientation_rejects_reflection_with_identical_edge_lengths():
    bind = np.eye(3)
    triangles = np.array([[0, 1, 2], [0, 0, 0], [0, 1, -1]])
    surface = _surface_orientation(bind, triangles, np.ones(3), np.eye(3)[None], 1.)
    assert surface[0].shape == (3, 1)
    folded = bind[[0, 2, 1]][None]
    delta = bind[None]-folded
    diagonal, gradient, cross = _fold_penalty(surface, folded, delta, np.ones((1, 1)))
    assert diagonal.sum() > 0 and gradient.sum() < 0
    hessian = np.diag(diagonal) + (cross+cross.T).toarray()
    assert np.linalg.eigvalsh(hessian).min() >= -1.e-9

    def loss(values):
        a, b, c = (folded + delta*values[:, None])[0]
        area = np.dot(np.cross(b-a, c-a), surface[1][0, 0])
        return .5*min(0., area-.8)**2

    h = 1.e-5
    diff = [(loss(dx)-loss(-dx))/(2*h) for dx in h*np.eye(3)]
    np.testing.assert_allclose(gradient, diff, atol=1.e-7)
    _, gradient, _ = _fold_penalty(surface, bind[None], delta, np.ones((1, 1)))
    np.testing.assert_array_equal(gradient, 0.)


@pytest.mark.parametrize("side", ["l", "r"])
def test_twisted_sleeve_keeps_volume_without_changing_the_hand(side):
    rig = toy_warrior()["spec"]
    names = [j.joint_id for j in rig.joints]
    upper, lower = [names.index(k+side) for k in ("upper_arm_", "lower_arm_")]
    shoulder, elbow = rest_world(rig)[[upper, lower], :3, 3]
    axis = elbow-shoulder
    direction = axis/np.linalg.norm(axis)
    u = np.cross(direction, [0., 1., 0.])
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    phase = np.arange(16)*np.pi/8
    circle = .15*np.linalg.norm(axis)*(np.cos(phase)[:, None]*u+np.sin(phase)[:, None]*v)
    vertices = np.vstack([shoulder+d*axis+circle for d in np.linspace(.2,.8,5)])
    xyz = np.column_stack([vertices, np.ones(len(vertices))])
    ids = np.arange(len(vertices)).reshape(-1,16)
    faces = []
    for row, next_row in zip(ids, ids[1:]):
        faces.extend(np.column_stack((row, np.roll(row, -1), next_row)))
        faces.extend(np.column_stack((next_row, np.roll(row, -1), np.roll(next_row, -1))))
    joints = np.tile([upper, names.index("chest"), 0, 0], (len(xyz), 1))
    weights = np.tile([.5,.5,0.,0.], (len(xyz), 1))
    joints[0,2] = names.index("hand_"+side)
    weights[0] = [.45,.45,.1,0.]
    clip = MotionClip.rest(rig, frames=12)
    clip.rotations[:, upper] = axis_angle_to_quat(direction, np.linspace(0.,1.6,12))
    changed, slots, fitted = _preserve_volume(
        rig, clip, "hand_"+side, xyz, joints, weights, np.asarray(faces),
        (np.arange(len(xyz)), joints, weights),
    )
    np.testing.assert_array_equal(changed, np.arange(len(xyz)))
    np.testing.assert_array_equal(slots, joints)
    np.testing.assert_allclose(fitted.sum(axis=1), 1., atol=1.e-12)
    np.testing.assert_array_equal(fitted[0], weights[0])
    assert fitted.min() >= 0

    def widths(w, row):
        # An axial twist acts as a complex rotation in the radial plane.
        placed = np.exp(1j*phase)*(w[row,1] + w[row,0]*np.exp(1.6j))
        return abs(placed[:8]-placed[8:])

    for row in ids[1:-1]:
        assert np.mean(widths(fitted, row)) > np.mean(widths(weights, row))

    baseline = weights.copy()
    baseline[1:, :2] = [.6, .4]
    rigid = baseline.copy()
    rigid[:, :3] = [1., 0., 0.]
    report = measure(rig, clip, "hand_"+side, xyz, np.asarray(faces),
                     (joints, baseline), (joints, rigid), samples=[0, 6, 11])
    assert report["status"] == "diagnostic"
    assert report["samples"] == [0, 6, 11]
    assert report["before"]["peak_relative_width_error"] > .25
    assert report["after"]["peak_relative_width_error"] < 1.e-12
    assert report["before"]["peak_width_frame"] == 11
    moved = xyz.copy()
    moved[ids[2, 0], 0] += .001
    with pytest.raises(ValueError, match="identical bind positions"):
        measure(rig, clip, "hand_"+side, xyz, np.asarray(faces),
                (joints, baseline), (joints, rigid), target_points=moved)
    neutral = MotionClip.rest(rig, frames=12)
    paired = measure(rig, clip, "hand_"+side, xyz, np.asarray(faces),
                     (joints, baseline), (joints, baseline), paired_clip=neutral)
    assert paired["after"]["peak_relative_width_error"] < 1.e-12
    assert paired["motion_change"]["max_wrist_deg"] == pytest.approx(np.degrees(1.6))
    with pytest.raises(ValueError, match="sampling clock"):
        measure(rig, clip, "hand_"+side, xyz, np.asarray(faces), (joints, baseline),
                (joints, baseline), paired_clip=MotionClip.rest(rig, frames=13))
    with pytest.raises(ValueError, match="frame indices"):
        measure(rig, clip, "hand_"+side, xyz, np.asarray(faces), (joints, baseline),
                (joints, rigid), samples=[-1])


def test_empty_material_support_cannot_be_reported_as_perfect():
    rig = toy_warrior()["spec"]
    clip = MotionClip.rest(rig, frames=2)
    joints = np.zeros((3, 4), int)
    weights = np.tile([1., 0., 0., 0.], (3, 1))
    report = measure(rig, clip, "hand_r", np.eye(3), np.array([[0,1,2]]),
                     (joints, weights), (joints, weights))
    assert report["status"] == "unmeasurable" and "after" not in report
