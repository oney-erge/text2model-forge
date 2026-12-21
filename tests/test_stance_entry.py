"""Entry steps preserve the walking keys and the standing boot."""

import numpy as np
import pytest

from text2model_forge.articulation.motion import axis_angle_to_quat
from text2model_forge.asset_language.handling import _world
from text2model_forge.asset_language.mount_sampling import adaptive_mount
from text2model_forge.asset_language.stance_entry import _pose, prepend_stance
from text2model_forge.asset_language.timing import _Clip, _pack_glb, _read


def _leg_asset(lift=.081, base=.001):
    blob = bytearray()
    views, accessors = [], []

    def store(a, kind):
        values = np.ascontiguousarray(a, dtype="<u2" if kind == "VEC4U" else "<f4")
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=values.nbytes))
        accessors.append(dict(bufferView=len(views)-1, count=len(values),
                              componentType=5123 if kind == "VEC4U" else 5126,
                              type="VEC4" if kind == "VEC4U" else kind))
        blob.extend(values.tobytes())
        return len(accessors)-1

    nodes = [dict(name="body", mesh=0, skin=0), dict(name="pelvis", children=[])]
    channels, samplers = [], []
    vertices, joints = [], []
    binds = [np.eye(4)]
    clock = store(np.array([1., 2.]), "SCALAR")
    for side, x, raised in [("l", .12, lift), ("r", -.12, 0.)]:
        parent = 1
        previous = np.zeros(3)
        for name, point in zip(("thigh", "calf", "foot"),
                               [[x, .91, 0.], [x, .60, .27 if raised else .11], [x, .14+raised, .06+3*raised]]):
            i = len(nodes)
            nodes[parent].setdefault("children", []).append(i)
            nodes.append(dict(name=name+"_"+side, translation=(point-previous).tolist()))
            m = np.eye(4)
            m[:3, 3] = -np.array(point)
            binds.append(m.T)
            q = np.array([[0., 0., 0., 1.], [.1, 0., 0., np.sqrt(.99)]])
            channels.append(dict(sampler=len(samplers), target=dict(node=i, path="rotation")))
            samplers.append(dict(input=clock, output=store(q, "VEC4")))
            previous = np.asarray(point)
            parent = i
        for z in (-.04, .06, .16):
            vertices.append([x, raised+base, previous[2]+z])
            joints.append([parent-1, 0, 0, 0])
    attrs = dict(POSITION=store(vertices, "VEC3"), JOINTS_0=store(joints, "VEC4U"),
                 WEIGHTS_0=store([[1., 0., 0., 0.]]*len(vertices), "VEC4"))
    skin = dict(joints=list(range(1, len(nodes))), inverseBindMatrices=store(binds, "MAT4"))
    doc = dict(asset={"version": "2.0"}, nodes=nodes, bufferViews=views, accessors=accessors,
               animations=[dict(name="walk", channels=channels, samplers=samplers)],
               meshes=[dict(primitives=[dict(attributes=attrs)])], skins=[skin],
               buffers=[dict(byteLength=len(blob))])
    return _pack_glb(doc, blob)


def test_stance_grounding_preserves_data_and_does_not_slide_before_takeoff():
    events = [dict(phase="retract", start=.55, end=1.)]
    source = _leg_asset()
    result, report = prepend_stance(source, "walk", events)
    assert report["corrected"] and report["side"] == "l"
    assert report["original_clearance_m"] == pytest.approx(.082, abs=1.e-6)
    assert report["min_step_clearance_m"] >= .00099
    clip = _read(result, "walk")
    for leg in _pose(clip, 0):
        assert leg["low"] == pytest.approx(.001, abs=1.e-6)
    before = _read(source, "walk")
    for i in range(2, 8):
        old, new = before.tracks[i, "rotation"][1], clip.tracks[i, "rotation"][1]
        np.testing.assert_array_equal(new[-len(old):], old)
    for foot, end in [(4, .55), (7, 1.)]:
        p, _ = _world(clip, foot, np.linspace(0., end, 20))
        np.testing.assert_allclose(p-p[0], 0., atol=1.e-7)


def test_entry_requires_contact_and_preserves_an_existing_stance():
    events = [dict(phase="retract", start=.55, end=1.)]
    grounded = _leg_asset(lift=0.)
    assert prepend_stance(grounded, "walk", events)[0] == grounded
    with pytest.raises(ValueError, match="supporting boot"):
        prepend_stance(_leg_asset(base=.02), "walk", events)


def test_oblique_hinge_reaches_without_sideways_rotation_or_sole_tilt():
    from text2model_forge.articulation.contracts import Joint
    from text2model_forge.articulation.motion import matrix_to_quat, quat_to_matrix, swing_twist
    from text2model_forge.asset_language.stance_entry import _chain

    axis = np.array([1., .2, .07])
    axis /= np.linalg.norm(axis)
    joint = Joint(joint_id="bend", kind="revolute", lower=0., upper=1.4, axis=tuple(axis),
                  translation=(.03, -.41, .09), rotation_xyzw=(0., 0., 0., 1.), confidence=1.)
    hip, knee, lower = np.zeros(3), np.array(joint.translation), np.array([.06, -.35, .03])
    shin = quat_to_matrix(axis_angle_to_quat(axis, .55))
    ankle = knee + shin @ lower
    original = (hip, knee, ankle), (np.eye(3), shin, np.eye(3))
    turn = quat_to_matrix(axis_angle_to_quat([0., 0., 1.], .42))
    target = turn @ (knee + quat_to_matrix(axis_angle_to_quat(axis, .92)) @ lower)
    (_, pivot, tip), (upper_r, lower_r, sole) = _chain(original, target, joint)
    off_axis, angle = swing_twist(matrix_to_quat(upper_r.T @ lower_r), axis)
    assert off_axis < 1.e-10 and angle == pytest.approx(.92)
    np.testing.assert_allclose(upper_r @ knee, pivot)
    np.testing.assert_allclose(pivot + lower_r @ lower, target)
    np.testing.assert_allclose(tip, target)
    np.testing.assert_allclose(sole, np.eye(3))
    with pytest.raises(ValueError, match="hinge limits"):
        _chain(original, target, joint.model_copy(update={"upper": .56}))


def test_retimed_root_keys_follow_curved_motion_between_source_keys():
    keys = np.array([0., .1, .2])
    q = axis_angle_to_quat([0., 1., 0.], np.array([0., 0., .7]))
    clip = _Clip(dict(nodes=[dict(name="wrist")]), b"", 0, {0: keys}, {(0, "rotation"): (0, q, "LINEAR")})
    weapon = dict(translation=[.1, 0., 0.], rotation=[0., 0., 0., 1.])
    grid, pos, _, report = adaptive_mount(clip, 0, weapon, 1.5, .8)
    assert len(grid) > len(keys)
    assert np.sum(grid < 1.625) == 1
    assert grid[0] == 1.5 and grid[-1] == 1.75
    assert report["max_interpolated_error_m"] < 1.e-6
    t = np.linspace(1.5, 1.75, 1001)
    _, rot = _world(clip, 0, (t-1.5)*.8)
    expected = rot @ weapon["translation"]
    actual = np.column_stack([np.interp(t, grid, a) for a in pos.T])
    assert np.linalg.norm(actual-expected, axis=1).max() < 1.e-6
