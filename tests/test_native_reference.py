"""Regression checks for the path from a textured D2 result to an editable skin."""

import hashlib
import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from text2model_forge.asset_language.reference_projection import project_front
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb


def construction():
    image = Image.new("RGBA", (96, 128))
    image.paste((181, 66, 38, 255), (18, 4, 78, 124))
    return image


def textured_body():
    mesh = trimesh.creation.box(extents=(1, 2, 0.5))
    mesh.unmerge_vertices()
    _ = mesh.vertex_normals
    texture = Image.new("RGB", (32, 32), (181, 66, 38))
    texture.paste((32, 110, 226), (16, 0, 32, 32))
    uv = np.full((len(mesh.vertices), 2), 0.25)
    uv[mesh.vertices[:, 2] < 0, 0] = 0.75
    material = trimesh.visual.material.PBRMaterial(
        name="native", baseColorTexture=texture,
        metallicRoughnessTexture=Image.new("RGB", (8, 8), (0, 160, 24)),
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    scene = trimesh.Scene(mesh)
    doc, binary = _unpack_glb(scene.export(file_type="glb"))
    doc["nodes"][0]["translation"] = [3, 1, 2]
    return _pack_glb(doc, binary)


def test_native_preserves_both_material_maps_and_back_without_reprojection():
    source = textured_body()
    doc, original = _unpack_glb(source)
    glb, receipt, _, front = project_front(source, construction(), height_m=1.6, atlas_size=512)
    result, blob = _unpack_glb(glb)
    assert receipt["surface_method"] == "native_pbr"
    assert receipt["projected_triangles"] == 0
    assert receipt["sha256"] == hashlib.sha256(glb).hexdigest()
    assert blob.startswith(original)
    for key in ("textures", "images", "materials"):
        assert result[key] == doc[key]
    attrs = result["meshes"][0]["primitives"][0]["attributes"]
    assert attrs["TEXCOORD_0"] == doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
    positions = _array(result, blob, attrs["POSITION"], 3)
    np.testing.assert_allclose(positions.min(axis=0), [-0.4, 0, -0.2], atol=1e-6)
    np.testing.assert_allclose(positions.max(axis=0), [0.4, 1.6, 0.2], atol=1e-6)
    assert all("mesh" in result["nodes"][i] for i in result["scenes"][0]["nodes"])
    assert front.getpixel((48, 64)) == (181, 66, 38)
    from text2model_forge.asset_language.appearance_audit import audit_appearance

    _, views = audit_appearance(glb, construction(), front_axis="+z", up_axis="+y")
    assert views["raw_back"].getpixel((48, 64)) == (32, 110, 226)


def test_native_rejects_reflections_and_unselected_meshes():
    for bad in ("mirror", "hidden"):
        doc, blob = _unpack_glb(textured_body())
        if bad == "mirror":
            doc["nodes"][0]["scale"] = [-1, 1, 1]
        else:
            doc["scenes"][0]["nodes"] = []
        with pytest.raises(ValueError, match="mirrored|scene"):
            project_front(_pack_glb(doc, blob), construction())


def test_build_stops_before_atlas_or_skin_for_one_view_vertex_color(tmp_path):
    from text2model_forge.asset_language.reference_review import inspect_reference

    mesh = trimesh.creation.box(extents=(0.5, 1, 2))
    mesh.visual.vertex_colors = [128, 40, 30, 255]
    data = mesh.export(file_type="glb")
    image = tmp_path / "reference.png"
    construction().save(image)
    out = tmp_path / "evidence"
    result = inspect_reference(data, image, out)
    assert result["status"] == "blocked"
    assert "vertex_color_only" in result["blockers"]
    assert (out / "comparison.png").is_file()
    assert not (out / "surface.glb").exists()


def test_hollow_armour_anchors_land_inside_body_not_on_plate(monkeypatch):
    from text2model_forge.asset_language import pose_fit

    # A narrow metal wall on either side of an empty torso cavity. The depth
    # prior would put the hips almost on the rear wall, shoulders on the front.
    hits = np.array([-0.12, -0.119, 0.119, 0.12])
    monkeypatch.setattr(pose_fit, "_ray_depth", lambda *args: hits)
    points = [{"x": 0.65 if i % 2 else 0.35, "y": 0.05 + i / 35, "visibility": 1.0}
              for i in range(33)]
    world = [dict(p, z=0.1 if i >= 23 else -0.1) for i, p in enumerate(points)]
    _, fit = pose_fit.fit_pose(textured_body(), construction(), points, world)
    assert all(abs(p["point"][1]) < 0.03 for p in fit["observed"].values())
    assert fit["observed"]["23"]["depth_method"] == "shell_envelope"


def test_two_solid_layers_use_nearest_interior():
    from text2model_forge.asset_language.pose_fit import _joint_depth

    position, method = _joint_depth(np.array([-0.2, -0.08, 0.02, 0.2]), 0.15)
    assert 0.05 < position < 0.17
    assert method == "solid_interval"


def test_previous_one_view_route_cannot_launch_binding_or_create_a_project(tmp_path, monkeypatch):
    from text2model_forge.asset_language import reference_run
    from text2model_forge.asset_language.syntax import parse

    program = parse('''asset 1 test "A traveler"
part body skin - - traveller reference
phase crossing walk body 1 1 "Walk"''')
    image = tmp_path / "body.png"
    construction().save(image)
    landmarks = tmp_path / "pose.json"
    landmarks.write_text(json.dumps({"image_sha256": hashlib.sha256(image.read_bytes()).hexdigest()}))
    mesh = trimesh.creation.box(extents=(0.5, 1, 2))
    mesh.visual.vertex_colors = [128, 40, 30, 255]
    source = mesh.export(file_type="glb")
    monkeypatch.setattr(reference_run, "fit_pose", lambda *a: pytest.fail("pose should never run"))
    report = reference_run.build_reference(program, source, image, landmarks, tmp_path / "trial",
                                           workspace=tmp_path / "workspace", project_id="trial")
    assert report["status"] == "blocked"
    assert not (tmp_path / "workspace").exists()
    assert not (tmp_path / "trial/asset.glb").exists()
    assert (tmp_path / "trial/review/comparison.png").exists()


def test_reference_rejects_wrong_landmarks_and_unobserved_eyes(tmp_path):
    from text2model_forge.asset_language.reference_review import inspect_reference

    image = tmp_path / "body.png"
    construction().save(image)
    with pytest.raises(ValueError, match="exact construction image"):
        inspect_reference(textured_body(), image, tmp_path / "bad", points={"image_sha256": "wrong"})
    result = inspect_reference(textured_body(), image, tmp_path / "eyes", protected=["left_eye"])
    assert "protected_eyes" in result["blockers"]
    assert not result["visual_approval"]
    with pytest.raises(ValueError, match="copy"):
        inspect_reference(textured_body(), image, tmp_path / "fake", back_image=image)
    # Re-encoding identical front pixels cannot establish rear evidence.
    other = tmp_path / "repacked.png"
    construction().save(other, compress_level=0)
    assert other.read_bytes() != image.read_bytes()
    with pytest.raises(ValueError, match="copy"):
        inspect_reference(textured_body(), image, tmp_path / "duplicate", back_image=other)


@pytest.mark.parametrize("view", ["front", "back"])
def test_registered_texture_variant_changes_only_requested_view(view):
    from text2model_forge.asset_language.registered_paint import refine_view

    doc, binary = _unpack_glb(textured_body())
    part = doc["meshes"][0]["primitives"][0]
    attrs = part["attributes"]
    xyz = _array(doc, binary, attrs["POSITION"], 3)
    uv = _array(doc, binary, attrs["TEXCOORD_0"], 2)
    # Use distinct UV charts on the front and back faces.
    uv[:, 0] += xyz[:, 0] * 0.4
    uv[:, 1] = 0.5 + xyz[:, 1] * 0.45
    faces = _array(doc, binary, part["indices"], 1).reshape(-1, 3)
    uv[faces[np.ptp(xyz[faces, 2], axis=1) > 0]] = 0
    accessor = doc["accessors"][attrs["TEXCOORD_0"]]
    v = doc["bufferViews"][accessor["bufferView"]]
    start = v.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    original = _pack_glb(doc, binary[:start] + uv.tobytes() + binary[start + uv.nbytes:])
    image = construction()
    image.paste((163, 82, 56) if view == "front" else (50, 145, 193), (18, 4, 78, 124))
    result, report = refine_view(original, image, view=view)
    assert report["opposite_view_pixels_unchanged"]
    assert report["after"]["front_rgb_mae"] < report["before"]["front_rgb_mae"]
    new, blob = _unpack_glb(result)
    assert blob.startswith(_unpack_glb(original)[1])
    assert new["accessors"] == doc["accessors"]
    assert new["materials"][-1]["pbrMetallicRoughness"]["metallicRoughnessTexture"] == (
        doc["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"]
    )


def test_reuse_requires_the_original_skin_and_exact_fit(tmp_path):
    from text2model_forge.asset_language.reference_run import _skin_checkpoint

    (tmp_path / "skin.json").write_text("{}")
    (tmp_path / "skinned.glb").write_bytes(b"stale")
    with pytest.raises(ValueError, match="stale skin"):
        _skin_checkpoint(b"source", None, "rig", "volume-taper", None, tmp_path)


def test_playback_refuses_stale_board_and_asset_before_launching_blender(tmp_path):
    from text2model_forge.asset_language.build_review import review_build
    from text2model_forge.asset_language.syntax import parse

    program = parse('''asset 1 test "A traveler"
part body skin - - traveller reference
phase crossing walk body 1 1 "Walk"''')
    (tmp_path / "program.json").write_text(program.model_dump_json())
    data = textured_body()
    (tmp_path / "asset.glb").write_bytes(data)
    receipt = {"revision": program.revision, "asset_sha256": hashlib.sha256(data).hexdigest(),
               "source_sha256": "raw", "image_sha256": "image"}
    (tmp_path / "build.json").write_text(json.dumps(receipt))
    review = tmp_path / "review"
    review.mkdir()
    (review / "review.json").write_text(json.dumps({
        "raw": {"sha256": "raw"}, "image_sha256": "image", "comparison_sha256": "stale",
    }))
    (review / "comparison.png").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="construction evidence"):
        review_build(tmp_path, tmp_path / "result")
    (tmp_path / "asset.glb").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="has changed"):
        review_build(tmp_path, tmp_path / "result")
    assert not (tmp_path / "result").exists()
