"""Aperture samples are additive, mirrored and safe at interpolated weights."""

import json

import numpy as np
import pytest

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.asset_language.anatomical_hand import _Surface, _clear_shaft, _fair
from text2model_forge.asset_language.finger_pose import _clearance, sample_grip
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb


def _skin(radius, sign):
    # Use the actual contact solver on an elliptical cuff. Its topology and
    # side are independent of the language's choice of a hand socket.
    a = np.arange(24)*np.pi/12
    cuff = np.column_stack([np.full(24, -.093), .040*np.cos(a), .026*np.sin(a)])
    hand = _Surface(len(cuff), .088, radius)
    hand.palm(cuff, np.arange(len(cuff)), None)
    tri = np.asarray(hand.faces)
    mapping = np.asarray(hand.mapping)
    local = _fair(cuff, np.asarray(hand.xyz), tri, mapping[:, 0], mapping, radius)
    _clear_shaft(local, len(cuff), tri, radius)
    socket = "hand_l" if sign > 0 else "hand_r"
    wrist = np.array([.1, .2, .8])
    offset = np.array([0., -.09, 0.])
    frame = dict(hand_axis=[0., -.8, .6], shaft=[0., 0., sign], offset_m=offset.tolist())
    # Grip x points -Y, shaft along +/-Z. An oblique hand axis exercises
    # the frame projection and the reversal of reflected triangles.
    axes = np.array([[0., 0., -1.], [-1., 0., 0.], [0., sign, 0.]])
    if sign < 0:
        tri = tri[:, ::-1]
    points = ((local @ axes.T + wrist + offset) @ BASIS).astype("<f4")
    normals = np.tile(np.array([[0., 0., 1.]], dtype="<f4"), (len(points), 1))
    rig = ArticulationSpec(source_sha256="0"*64, family="test", coordinate_system="Z up", joints=[
        Joint(joint_id=socket, kind="ball", translation=tuple(wrist),
              rotation_xyzw=(0., 0., 0., 1.), confidence=1.),
    ])
    blob = bytearray()
    views, accessors = [], []
    for arr in (points, normals, tri.astype("<u4").ravel()):
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=arr.nbytes))
        blob.extend(arr.tobytes())
        accessors.append(dict(bufferView=len(views)-1, count=len(arr),
                              type="VEC3" if arr.ndim == 2 else "SCALAR",
                              componentType=5126 if arr.ndim == 2 else 5125))
    primitive = dict(attributes={"POSITION": 0, "NORMAL": 1}, indices=2, extras={"fitted_hand": socket})
    doc = dict(asset={"version": "2.0"}, buffers=[dict(byteLength=len(blob))],
               bufferViews=views, accessors=accessors, meshes=[{"primitives": [primitive]}],
               nodes=[dict(name=socket, extras=dict(forge_grasp=frame))])
    return _pack_glb(doc, blob), rig, socket, local, axes, normals, np.vstack([np.zeros((len(cuff), 4)), mapping])


def _lengths(xyz, indices, width):
    rings = xyz[:, indices[:-1]].reshape(len(xyz), -1, width, 3)
    centers = np.concatenate([rings.mean(axis=2), xyz[:, indices[-1]:indices[-1]+1]], axis=1)
    return np.linalg.norm(np.diff(centers, axis=1), axis=2)


@pytest.mark.parametrize("sign,radius", [(-1, .013), (1, .022)])
def test_three_link_skin_recovers_measured_surface_on_both_hands(sign, radius):
    from pathlib import Path
    from text2model_forge.asset_language.finger_chain import solve
    from text2model_forge.asset_language.handling_score import parse_handling
    from text2model_forge.asset_language.texture_regions import _array

    score = parse_handling((Path(__file__).parents[1]/"examples/asset-language/handling/power.forge").read_text())
    src, rig, socket, *_ = _skin(radius, sign)
    doc, blob = _unpack_glb(src)
    xyz = _array(doc, blob, 0, 3).astype(float)
    sample = sample_grip(src, rig, socket, grasp=score.grasp)
    target = xyz+sample["deltas"]
    pivot, rot, slots, w, residual = solve(target, sample["meta"], score.grasp.links)
    ids = sample["meta"][:, 0] > 0
    np.testing.assert_allclose(w[ids].sum(axis=1), 1.)
    assert set(slots[w > 0]) == set(range(16))
    np.testing.assert_allclose(np.linalg.det(rot), 1., atol=1.e-8)
    # Independent forward kinematics and weighted skin at every authored pose.
    actual = np.zeros_like(target)
    for k, matrices in enumerate(rot):
        local = xyz+residual[k]
        actual[k] = w[:, :1]*local
        for i, r in enumerate(matrices):
            if i % 3 == 0:
                anchor = pivot[i].copy()
            else:
                anchor += matrices[i-1] @ (pivot[i]-pivot[i-1])
            mass = (w*(slots == i+1)).sum(axis=1)
            actual[k] += mass[:, None]*((local-pivot[i]) @ r.T + anchor)
    np.testing.assert_allclose(actual[:, ids], target[:, ids], atol=1.e-7)
    np.testing.assert_array_equal(residual[:, ~ids], 0.)
    assert np.max(abs(residual)) < np.max(abs(sample["deltas"]))*.25


@pytest.mark.parametrize("sign,radius,steps", [(-1, .013, 5), (1, .017, 9), (-1, .022, 7)])
def test_open_and_reverse_in_original_skin(sign, radius, steps):
    source, rig, socket, local, axes, normals, mapping = _skin(radius, sign)
    grip = sample_grip(source, rig, socket, steps=steps)
    assert (grip["mesh_index"], grip["primitive_index"]) == (0, 0)
    np.testing.assert_allclose(grip["exit_direction"], [-1., 0., 0.])
    np.testing.assert_allclose(grip["levels"], np.linspace(0., 1., steps))
    for channel in ("deltas", "normals"):
        assert grip[channel].dtype == np.float32
        np.testing.assert_array_equal(grip[channel][0], 0.)
        np.testing.assert_array_equal(grip[channel][:, mapping[:, 0] == 0], 0.)
    np.testing.assert_allclose(np.linalg.norm(normals + grip["normals"], axis=2), 1., atol=2.e-7)
    poses = local + grip["deltas"] @ BASIS.T @ axes
    for digit in range(1, 6):
        ids = np.flatnonzero(mapping[:, 0] == digit)
        width = np.count_nonzero(mapping[ids, 1] == mapping[ids[0], 1])
        lengths = _lengths(poses, ids, width)
        np.testing.assert_allclose(lengths-lengths[0], 0., atol=1.e-7)
        assert np.linalg.norm(poses[-1, ids[-1]] - poses[0, ids[-1]]) > radius
    report = grip["report"]
    json.dumps(report, allow_nan=False)
    assert report["tested_apertures"] == 4*(steps-1) + 1
    assert report["frames_with_self_contact"] == 0
    assert report["closed_contact_radius_m"] == pytest.approx(radius, abs=1.e-7)
    assert min(report["min_cylinder_clearance_m"], report["exit_clearance_m"]) >= -1.e-6


def test_reject_unrelated_surface_or_insufficient_levels():
    source, rig, socket, *_ = _skin(.019, 1)
    with pytest.raises(ValueError, match="samples"):
        sample_grip(source, rig, socket, steps=4)
    with pytest.raises(ValueError, match="one fitted"):
        sample_grip(source, rig, "hand_r")
    doc, blob = _unpack_glb(source)
    wrong = bytearray(blob)
    accessor = doc["bufferViews"][2]
    indices = np.frombuffer(wrong, offset=accessor["byteOffset"], dtype="<u4")
    indices[np.argmax(indices)] = 0
    with pytest.raises(ValueError, match="connectivity"):
        sample_grip(_pack_glb(doc, wrong), rig, socket)


def test_swept_cylinder_detects_blockage_beyond_clear_origin():
    # The segment spans both sides of the exit ray in front of the shaft.
    tri = np.array([[0, 1, 2]])
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    xyz = np.array([[-.04, 0., .1], [.04, 0., .1], [.04, .02, .12]])
    assert _clearance(xyz, tri, edges) == pytest.approx(.1)
    assert _clearance(xyz, tri, edges, exit_ray=True) == 0.
