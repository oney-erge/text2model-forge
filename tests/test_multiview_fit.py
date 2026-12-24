"""A side observation must change depth while preserving a correct front and UV seams."""

import hashlib
import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from text2model_forge.asset_language.appearance_audit import _load, _render
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb


def _body(depth=1.):
    mesh = trimesh.creation.icosphere(subdivisions=3)
    mesh.unmerge_vertices()
    v = mesh.vertices
    v[:, 0] *= .46 - .15 * v[:, 1]
    v[:, 2] = depth * (.23 * v[:, 2] + .09 * v[:, 1] ** 2)
    _ = mesh.vertex_normals
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (32, 32), (100, 150, 190)),
        metallicRoughnessTexture=Image.new("RGB", (8, 8), (0, 150, 36)),
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.full((len(v), 2), .5), material=material)
    doc, blob = _unpack_glb(mesh.export(file_type="glb"))
    doc["nodes"][0]["translation"] = [1, 3, 5]
    return _pack_glb(doc, blob)


def _image(body, axis):
    v, f, mats, two = _load(body)
    v -= (v.max(0) + v.min(0)) / 2
    if axis == "right":
        v = v[:, [2, 1, 0]] * [-1, 1, 1]
    if axis == "left":
        v = v[:, [2, 1, 0]] * [1, 1, -1]
    color, _, mask = _render(v, f, mats, two, [127, 139], 116, (276, 264))
    return Image.fromarray(np.dstack([color, mask.astype(np.uint8) * 255]))


@pytest.mark.parametrize("axis", ["right", "left"])
def test_side_refines_depth_without_moving_front_or_seams(axis):
    from text2model_forge.asset_language.multiview_fit import fit_multiview

    source = _body(.84)
    target = _body()
    result, report = fit_multiview(source, {k: _image(target, k) for k in ("front", axis)},
                                    evidence="synthetic_control")
    json.dumps(report, allow_nan=False)
    assert report["evidence"] == "synthetic_control" and not report["visual_approval"]
    assert report["sha256"] == hashlib.sha256(result).hexdigest()
    assert report["source_sha256"] == hashlib.sha256(source).hexdigest()
    metrics = report["views"][axis]
    assert metrics["after_iou"] > metrics["before_iou"] + .08
    assert report["views"]["front"]["after_iou"] == 1.
    old, before = _unpack_glb(source)
    doc, blob = _unpack_glb(result)
    assert blob.startswith(before)
    for key in ("materials", "images", "textures", "nodes"):
        assert old[key] == doc[key]
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    assert attrs["TEXCOORD_0"] == old["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
    assert doc["meshes"][0]["primitives"][0]["indices"] == old["meshes"][0]["primitives"][0]["indices"]
    n = _array(doc, blob, attrs["NORMAL"], 3)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=1e-6)
    v0, v1, vt = [_load(mesh)[0] for mesh in (source, result, target)]
    np.testing.assert_array_equal(v1[:, :2], v0[:, :2])
    assert len(np.unique(v0, axis=0)) == len(np.unique(v1, axis=0))
    assert np.linalg.norm(v1 - vt) < .45 * np.linalg.norm(v0 - vt)


def test_multiview_declines_mismatched_duplicate_occluded_and_rigged_inputs():
    from text2model_forge.asset_language.multiview_fit import fit_multiview

    source = _body()
    front = _image(source, "front")
    side = _image(source, "right")
    blocked = side.copy()
    blocked.paste((0, 0, 0, 0), (0, 105, blocked.width, 130))
    clipped = side.crop((0, 42, side.width, side.height))
    for views in [
        {"front": front},
        {"front": front, "right": front.copy()},
        {"front": front, "back": front.transpose(Image.Transpose.FLIP_LEFT_RIGHT)},
        {"front": front, "back": side},
        {"front": front, "right": clipped},
        {"front": front, "right": blocked},
        {"front": front, "right": side.convert("RGB")},
        {"front": front, "profile": side},
    ]:
        with pytest.raises(ValueError):
            fit_multiview(source, views)
    doc, blob = _unpack_glb(source)
    doc["skins"] = [{"joints": [0]}]
    with pytest.raises(ValueError):
        fit_multiview(_pack_glb(doc, blob), {"front": front, "right": side})


def test_cardinal_cameras_match_independent_yaw_on_rotated_node():
    """A +X camera sees the nose on the left, regardless of mesh-local axes."""
    from text2model_forge.asset_language.multiview_fit import fit_multiview

    doc, blob = _unpack_glb(_body())
    # Rotate and translate the node so both X and Z are asymmetric in world space.
    half = np.deg2rad(19.)
    root = doc["nodes"][0]
    root["rotation"] = [0., np.sin(half), 0., np.cos(half)]
    root["scale"] = [1.7] * 3
    source = _pack_glb(doc, blob)
    v, f, mats, two = _load(source)
    v -= (v.max(0) + v.min(0)) / 2
    views = {}
    for camera, degrees in [("front", 0), ("right", 90), ("back", 180), ("left", -90)]:
        # Apply inverse camera rotation in world space independently of the fitted camera table.
        angle = np.deg2rad(-degrees)
        rot = trimesh.transformations.rotation_matrix(angle, [0., 1., 0.])
        view = trimesh.transformations.transform_points(v, rot)
        color, _, mask = _render(view, f, mats, two, [164, 152], 260 / np.ptp(v[:, 1]), (304, 342))
        # Use different colors for each camera so exact mirror rejection cannot conceal a sign bug.
        color[mask, 0] = degrees % 255
        views[camera] = Image.fromarray(np.dstack([color, mask.astype(np.uint8) * 255]))
    result, receipt = fit_multiview(source, views, evidence="synthetic_control")
    assert result == source
    for measurement in receipt["views"].values():
        assert measurement["before_iou"] > .97
        assert measurement["after_iou"] == measurement["before_iou"]
    with pytest.raises(ValueError, match="register|opposite"):
        fit_multiview(source, {"front": views["front"], "right": views["left"]})


def test_profile_uses_measured_orientation_and_rejects_ambiguity():
    from text2model_forge.asset_language.multiview_fit import resolve_profile

    source = _body()
    for name in ("left", "right"):
        image = _image(source, name)
        pixels = image.tobytes()
        observed, receipt = resolve_profile(source, image)
        assert observed == name == receipt["observed"]
        assert receipt["visual_approval"] is False
        assert receipt["source_sha256"] == hashlib.sha256(source).hexdigest()
        assert receipt["rgba_sha256"] == hashlib.sha256(pixels).hexdigest()
        assert receipt["iou"][name] > .97
        assert abs(receipt["iou"]["left"] - receipt["iou"]["right"]) > receipt["minimum_margin"]
        assert image.tobytes() == pixels
    symmetric = np.asarray(image).copy()
    symmetric[:, :, 3] = np.maximum(symmetric[:, :, 3], symmetric[:, ::-1, 3])
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_profile(source, Image.fromarray(symmetric))
    with pytest.raises(ValueError, match="register"):
        resolve_profile(source, _image(source, "front"))


def test_spline_derivatives_agree_with_surface_motion_even_at_knots():
    from text2model_forge.asset_language.multiview_fit import _CELLS, _MAX_SLOPE, _field

    y = np.linspace(-.5, .5, 257)
    edges = np.column_stack((np.tile([-.1, .1], len(y)), np.repeat(y, 2)))
    # Opposing extremes ask for a fold at mid-height. Also inject one outlier.
    delta = -.8 * edges[:, 0] * np.sign(edges[:, 1])
    delta[2] = 4.
    controls = [np.column_stack((edges, delta))]
    probe = np.array([[0., 0.], [.5 / _CELLS, 1 / _CELLS], [-.03, -.08]])
    eps = 1e-6
    # Keep fixed bounds while perturbing the query samples.
    def evaluate(query):
        return _field(np.vstack((query, edges)), controls)[:len(probe)]

    values = evaluate(probe)
    assert np.abs(values[:, 1:]).max() <= _MAX_SLOPE + 1e-9
    assert np.abs(values[:, 1:]).max() > .01
    for i, direction in enumerate(np.eye(2)):
        difference = evaluate(probe + eps * direction) - evaluate(probe - eps * direction)
        np.testing.assert_allclose(difference[:, 0] / (2 * eps), values[:, 1 + i], atol=1e-7)
