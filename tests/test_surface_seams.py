"""Repair mismatched colors where split UV islands meet in three dimensions."""

import io
import json

import numpy as np
from PIL import Image
import trimesh

from text2model_forge.asset_language.texture_regions import _source
from text2model_forge.asset_language.timing import _unpack_glb


def _split_surface(hard=False):
    # Folded and planar versions share the same physical diagonal.
    pos = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    if hard:
        pos[4] = [.5, .5, 1.]
    mesh = trimesh.Trimesh(vertices=pos, faces=[[0, 1, 2], [3, 4, 5]], process=False)
    _ = mesh.vertex_normals
    image = Image.new("RGBA", (64, 32), (92, 70, 60, 255))
    image.paste((151, 114, 90, 255), (32, 0, 64, 32))
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image, metallicRoughnessTexture=Image.new("RGB", (8, 8), (0, 128, 5)))
    coords = [[.1, .2], [.4, .2], [.1, .8], [.9, .2], [.9, .8], [.6, .8]]
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.array(coords), material=material)
    return trimesh.Scene(mesh).export(file_type="glb")


def test_split_is_measured_in_3d_and_only_border_texels_are_changed():
    from text2model_forge.asset_language.surface_seams import refine_seams

    src = _split_surface()
    out, stats = refine_seams(src)
    json.dumps(stats, allow_nan=False)
    assert not stats["visual_approval"] and stats["paired_edges"] == 1
    assert stats["after"]["rgb_mae"] < stats["before"]["rgb_mae"] / 4
    doc, data = _unpack_glb(src)
    now, binary = _unpack_glb(out)
    assert binary.startswith(data) and doc["accessors"] == now["accessors"]
    assert now["materials"][-1]["pbrMetallicRoughness"]["metallicRoughnessTexture"] == (
        doc["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"])
    a, b = (np.array(Image.open(io.BytesIO(_source(x, 0, 0)[6])).convert("RGBA")) for x in (src, out))
    np.testing.assert_array_equal(a[:, :, 3], b[:, :, 3])
    np.testing.assert_array_equal(a[:4], b[:4])
    assert stats["changed_texels"] == int((a != b).any(2).sum())


def test_a_physical_crease_is_not_a_color_constraint():
    from text2model_forge.asset_language.surface_seams import refine_seams

    src = _split_surface(hard=True)
    out, stats = refine_seams(src)
    assert src == out and not stats["paired_edges"]
