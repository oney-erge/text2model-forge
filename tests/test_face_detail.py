"""A face projected on a bilinear atlas must survive GLB decoding, seams and shared UVs."""

from __future__ import annotations

import json

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from text2model_forge.asset_language.appearance_audit import audit_appearance
from text2model_forge.asset_language.timing import _unpack_glb


def _portrait(*, shared=False):
    # The two large triangles occupy adjacent UV islands. The sides and rear use
    # the other half of the same atlas unless the test deliberately mirrors it.
    mesh = trimesh.creation.box(extents=(1, 2, 0.5))
    mesh.unmerge_vertices()
    front = np.repeat(mesh.face_normals[:, 2] > 0, 3)
    uv = mesh.vertices[:, :2] * [0.45, 0.45] + [0.25, 0.5]
    if not shared:
        uv[~front, 0] += 0.5
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (256, 256), (160, 104, 80)),
        metallicRoughnessTexture=Image.new("RGB", (4, 4), (0, 140, 18)),
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    glb = trimesh.Scene(mesh).export(file_type="glb")
    image = Image.new("RGBA", (96, 128))
    image.paste((160, 104, 80, 255), (18, 4, 78, 124))
    draw = ImageDraw.Draw(image)
    for x in (41, 55):
        draw.ellipse((x-4, 29, x+4, 33), fill=(215, 200, 188))
        draw.ellipse((x-2, 29, x+2, 33), fill=(35, 30, 30))
        draw.point((x, 30), fill=(240, 227, 221))
    draw.line((42, 44, 54, 44), fill=(88, 30, 27), width=2)
    landmarks = {
        "eye_pixels": {"right_iris": [41, 31], "left_iris": [55, 31], "nose": [48, 39]},
        "face": [{"x": 48+15*np.cos(t), "y": 37+18*np.sin(t)}
                 for t in np.linspace(0, 2*np.pi, 64, endpoint=False)],
    }
    return glb, image, landmarks


def test_face_repair_is_local_and_keeps_existing_material_channels():
    from text2model_forge.asset_language.face_detail import refine_face

    source, image, points = _portrait()
    repaired, report = refine_face(source, image, points)
    json.dumps(report, allow_nan=False)
    assert report["status"] == "unreviewed face repair" and not report["visual_approval"]
    assert report["after"]["eyes_rgb_mae"] < report["before"]["eyes_rgb_mae"] / 2
    assert report["after"]["face_rgb_mae"] < report["before"]["face_rgb_mae"]
    assert report["after"]["eyes_gradient_cosine"] > 0.8
    old, original = _unpack_glb(source)
    new, data = _unpack_glb(repaired)
    assert data.startswith(original)
    assert old["accessors"] == new["accessors"]
    for doc in (old, new):
        material = doc["materials"][doc["meshes"][0]["primitives"][0]["material"]]
        assert material["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] == (
            old["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]
        )
    _, rendered = audit_appearance(source, image, repaired, front_axis="+z", up_axis="+y")
    np.testing.assert_array_equal(rendered["raw_back"], rendered["projected_back"])
    np.testing.assert_array_equal(np.array(rendered["raw_front"])[65:],
                                  np.array(rendered["projected_front"])[65:])


def test_registered_hair_and_neck_context_tracks_the_measured_face():
    from text2model_forge.asset_language.face_detail import refine_face

    source, image, points = _portrait()
    # Both horizontal details fall outside the original measured oval.
    image.paste((175, 118, 94, 255), (39, 10, 57, 13))
    image.paste((146, 95, 72, 255), (39, 61, 57, 64))
    fitted, report = refine_face(source, image, points)
    assert report["status"] == "unreviewed face repair"
    _, views = audit_appearance(source, image, fitted, front_axis="+z", up_axis="+y")
    for y in (11, 62):
        reference = np.asarray(image)[y, 43:53, :3].astype(float)
        def error(key):
            return np.abs(reference - np.asarray(views[key])[y, 43:53]).mean()
        assert error("projected_front") < error("raw_front")


@pytest.mark.parametrize("case", ["shared", "no_face", "one_iris", "background", "bad_coordinate"])
def test_face_repair_preserves_original_when_support_is_missing(case):
    from text2model_forge.asset_language.face_detail import refine_face

    source, image, points = _portrait(shared=case == "shared")
    if case == "no_face":
        points["face"] = []
    if case == "one_iris":
        del points["eye_pixels"]["left_iris"]
    if case == "background":
        image.paste((0, 0, 0, 0), (36, 25, 47, 35))
    if case == "bad_coordinate":
        points["face"][0]["x"] = float("nan")
    result, report = refine_face(source, image, points)
    assert result == source
    assert report["status"] == "skipped" and report["reason"] and not report["visual_approval"]
    json.dumps(report, allow_nan=False)


def test_exposure_fades_into_hidden_neighbor_across_a_uv_split():
    from text2model_forge.asset_language.face_detail import _exposure

    # Vertices 0 and 5 are the same point in space on different UV islands.
    xyz = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0],
                    [0, 0, 0], [0, -1, -1], [-1, 0, -1]])
    faces = np.array([[0, 1, 2], [2, 1, 3], [3, 1, 4], [5, 6, 7]])
    seen = np.array([True, True, True, False])
    at_corners = np.tile(np.eye(3), (3, 1))
    samples = np.repeat(np.arange(3), 3)
    support = _exposure(xyz, faces, seen, samples, at_corners, np.ones(len(samples)))
    assert support[0] == 0
    assert 0 < support[1] == support[2] < support[-1] == 1
    assert support[2] == support[3] and support[1] == support[4] == support[7]
