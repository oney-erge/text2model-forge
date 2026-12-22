"""Independent appearance evidence has to come from the stored surface."""

import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from text2model_forge.asset_language.appearance_audit import _first_hit, audit_appearance, rasterize
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb


def test_rasterizer_resolves_first_hit_and_ignores_degenerate_triangles():
    pixels = np.array([[0, 0], [0, 4], [4, 4]] * 2, dtype=float)
    faces = np.array([[0, 1, 2], [3, 4, 5], [0, 0, 1]])
    depth = np.repeat([0.1, 0.2], 3)
    colors = np.vstack((np.zeros((3, 3)), np.eye(3) * 100))
    z, ids, rgb = rasterize(pixels, depth, faces, colors, (6, 6))
    assert z[2, 1] == pytest.approx(0.2)
    assert ids[2, 1] == 1 and ids[5, 5] == -1
    np.testing.assert_allclose(rgb[2, 1], [50.0, 25.0, 25.0])
    assert np.isneginf(z[5, 5])


def test_a_batch_may_end_inside_a_triangle():
    chance = np.random.default_rng(4)
    pixels, depth = chance.uniform(-5, 45, (90, 2)), chance.random(90)
    faces = np.arange(90).reshape(-1, 3)
    near, ids, inner = _first_hit(pixels, depth, faces, (40, 40))
    assert 200 < (ids >= 0).sum() < 1600
    for batch in (7, 333):
        again = _first_hit(pixels, depth, faces, (40, 40), batch=batch)
        assert np.array_equal(near, again[0]) and np.array_equal(ids, again[1]) and np.array_equal(inner, again[2])


def test_unlit_glb_color_and_single_view_area_are_independent_of_reference():
    mesh = trimesh.creation.box(extents=[1, 1, 1])
    mesh.visual.vertex_colors = np.tile([128, 0, 0, 255], (len(mesh.vertices), 1))
    raw = mesh.export(file_type="glb")
    texture = Image.new("RGB", (8, 8), (80, 90, 100))
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.full((len(mesh.vertices), 2), 0.5),
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=texture),
    )
    projected = mesh.export(file_type="glb")
    reference = Image.new("RGBA", (64, 64))
    reference.paste((200, 200, 200, 255), (8, 8, 56, 56))
    report, images = audit_appearance(
        raw,
        reference,
        projected,
        front_axis="+z",
        up_axis="+y",
        landmarks={"palm": (30.0, 30.0), "missing": (0, 0)},
    )
    json.dumps(report, allow_nan=False)
    assert images["raw_front"].getpixel((30, 30)) == (188, 0, 0)
    assert images["projected_front"].getpixel((30, 30)) == (80, 90, 100)
    assert images["projected_back"].getpixel((30, 30)) == (80, 90, 100)
    for stage in ("raw", "projected"):
        assert report[stage]["reference_coverage"] == 1
        assert report[stage]["visible_surface_fraction"] == pytest.approx(1 / 6)
        assert report[stage]["observed_landmarks"] == 1
        assert report[stage]["landmarks"]["missing"]["rgb_mae"] is None
        assert report[stage]["front_detail_ratio"] is None
    assert report["projected"]["front_rgb_mae"] == pytest.approx(110)
    assert images["projected_palm"].size == images["reference_palm"].size


def test_unknown_view_and_nonisolated_image_are_refused():
    source = trimesh.creation.box().export(file_type="glb")
    with pytest.raises(ValueError, match="perpendicular"):
        audit_appearance(
            source, Image.new("RGBA", (64, 64)), front_axis="+z", up_axis="-z"
        )
    with pytest.raises(ValueError, match="isolated"):
        audit_appearance(source, Image.new("RGB", (64, 64)))


@pytest.mark.parametrize("double_sided", [True, False])
def test_one_sided_sheet_has_no_visible_back(double_sided):
    mesh = trimesh.Trimesh(
        vertices=[(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)],
        faces=[(0, 1, 2), (0, 2, 3)],
    )
    doc, blob = _unpack_glb(mesh.export(file_type="glb"))
    doc["materials"] = [{"doubleSided": double_sided}]
    doc["meshes"][0]["primitives"][0]["material"] = 0
    reference = Image.new("RGBA", (64, 64))
    reference.paste((255, 255, 255, 255), (8, 8, 56, 56))
    report, _ = audit_appearance(
        _pack_glb(doc, blob), reference, front_axis="+z", up_axis="+y"
    )
    assert report["raw"]["front_visible_pixels"] == 48 * 48
    assert report["raw"]["back_visible_pixels"] == (48 * 48 if double_sided else 0)
