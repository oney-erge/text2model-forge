"""Verify the fitted hand on an actual glTF skin, including the cut and the blend."""
import hashlib

import numpy as np
import pytest
import trimesh
from PIL import Image

from test_anatomical_hand import palm
from text2model_forge.asset_language.anatomical_hand import fit
from text2model_forge.asset_language.hand_surface import bind_hand, _material_profile, _wrist_blend
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.skin_import import bind_skin
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _unpack_glb
from text2model_forge.learn.synth.rigs import make_rig


def test_material_order_prevents_glove_color_bleeding_onto_tips():
    colors = np.repeat([.05, .8], 120)[:, None] * np.ones(3)
    result = _material_profile(colors, np.arange(240), [.25, .75], np.full((2, 3), .5))
    np.testing.assert_allclose(result, colors[[0, -1]])


def test_material_change_uses_measured_boundary_and_rejects_a_light_gradient():
    from text2model_forge.asset_language.hand_surface import _material_boundary

    t = np.linspace(0, 1, 600)
    for start in (.36, .66):
        palette = np.where(t[:, None] < start, [.04, .03, .02], [.29, .13, .09])
        palette[::20] = [.6, .5, .2]
        assert _material_boundary(palette, t)[0] == pytest.approx(start, abs=.02)
    gradual = .3 - .2*t[:, None]*np.ones(3)
    assert _material_boundary(gradual, t) is None


def test_hand_material_transition_is_independent_of_local_mesh_density():
    t = np.r_[np.linspace(0,1,1024), np.linspace(.05,.2,4096)]
    palette = np.where(t[:,None]<.6, [.03,.02,.01,.2,.8], [.38,.23,.16,.7,0.])
    actual = _material_profile(palette, t, [.55,.65], np.full((2,5), .5))
    np.testing.assert_allclose(actual, palette[[0,1023]])


def test_continuous_baked_shading_preserves_hue_and_material_parameters():
    t = np.linspace(0,1,960)
    base = np.array([.45,.3,.18])
    palette = np.column_stack([(1.-.7*t[:,None])*base, .2+0*t, .43+0*t])
    actual = _material_profile(palette, t, t, palette)
    np.testing.assert_allclose(actual[:,3:], palette[:,3:])
    np.testing.assert_allclose(actual[:,0]/actual[:,1], 1.5)
    assert actual[-1,0] > .7*actual[0,0]
    assert np.all((actual>=0.) & (actual<=1.))


def test_roughness_field_matches_the_original_vertices():
    from text2model_forge.asset_language.hand_surface import _pbr_field, _sample_parameters
    from text2model_forge.asset_language.appearance_audit import _texture

    doc = {"textures": [], "images": [], "bufferViews": []}
    blob = bytearray(b"abcd")
    values = np.array([[.08, .25], [.55, .01], [.91, .82]])
    material, uv = _pbr_field(doc, blob, values)
    texture = _texture(doc, blob, material["metallicRoughnessTexture"])
    np.testing.assert_allclose(_sample_parameters(texture, uv), values, atol=1e-6)
    assert doc["samplers"][-1]["minFilter"] == 9729


def test_harmonic_weight_transfer_pins_the_cuff_and_the_fingers():
    faces = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]])
    weight = np.array([[1., 0.], [.85, .15], [0., 1.], [.25, .75]])
    result = _wrist_blend(faces, weight, 1, 2)
    np.testing.assert_array_equal(result[:3], weight[:3])
    np.testing.assert_allclose(result[3], weight[:3].mean(0))
    np.testing.assert_allclose(result.sum(1), 1.)


def test_fit_binds_the_same_skin_at_the_seam_and_preserves_original_atlas():
    source = palm(hollow=True)
    points = source["points"]
    mesh = trimesh.Trimesh(points @ BASIS, source["faces"], process=False)
    _ = mesh.vertex_normals
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (8, 8), (145, 105, 97)),
        metallicRoughnessTexture=Image.new("RGB", (8, 8), (0, 128, 0)))
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.full((len(points), 2), .5), material=material)
    static = trimesh.Scene(mesh).export(file_type="glb")
    rig = make_rig("humanoid", "L1").model_copy(update={"source_sha256": hashlib.sha256(static).hexdigest()})
    skin, _ = bind_skin(static, rig, method="proximity")
    d, blob = _unpack_glb(skin)
    fitted = fit(**source)
    frame = {"hand_axis": [1., 0., 0.]}
    new, binary = _unpack_glb(bind_hand(skin, "hand_r", frame, fitted))
    assert new["images"] == d["images"] and binary.startswith(blob)
    assert new["skins"] == d["skins"] and new["textures"] == d["textures"]
    body, hand = new["meshes"][0]["primitives"]
    original = d["meshes"][0]["primitives"][0]["attributes"]
    assert hand["extras"]["fitted_hand"] == "hand_r"
    assert new["materials"][-1]["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(128/255)
    seam = np.unique(fitted["triangles"][fitted["triangles"] < len(points)])
    for key, size in [("POSITION", 3), ("JOINTS_0", 4), ("WEIGHTS_0", 4)]:
        data = _array(new, binary, hand["attributes"][key], size)
        before = _array(d, blob, original[key], size)
        np.testing.assert_array_equal(data[:len(seam)], before[seam])
    weights = _array(new, binary, hand["attributes"]["WEIGHTS_0"], 4)
    np.testing.assert_allclose(weights.sum(1), 1., atol=1e-6)
    slots = _array(new, binary, hand["attributes"]["JOINTS_0"], 4)
    fingers = np.flatnonzero(fitted["digits"]) + len(seam)
    hand_slot = [new["nodes"][i]["name"] for i in new["skins"][0]["joints"]].index("hand_r")
    assert np.all(slots[fingers, 0] == hand_slot) and np.all(weights[fingers, 0] == 1.)
    assert new["accessors"][body["indices"]]["count"] == 3 * int(fitted["keep"].sum())
    with pytest.raises(ValueError, match="invalid fitted"):
        bind_hand(skin, "hand_r", frame, dict(fitted, vertices=fitted["vertices"] * np.nan))
