"""Verify the adapter boundary without loading torch or a reconstruction model."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from text2model_forge.asset_language.appearance_audit import audit_appearance
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _unpack_glb

_script = Path(__file__).parents[1] / "resources/adapters/triposr_cpu.py"
_spec = importlib.util.spec_from_file_location("triposr_cpu", _script)
adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adapter)


@pytest.mark.parametrize("input_space", ["srgb", "linear"])
def test_glb_preserves_float_color_and_decodes_display_samples_once(input_space):
    mesh = trimesh.creation.box()
    rgb = np.tile([0.001, 0.5, 0.875], (len(mesh.vertices), 1))
    glb = adapter._colored_glb(mesh, rgb, input_space)
    doc, blob = _unpack_glb(glb)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    accessor = doc["accessors"][attrs["COLOR_0"]]
    assert accessor["type"] == "VEC3" and accessor["componentType"] == 5126
    assert "_LINEAR_RGB" not in attrs and "_LINEAR_RGB" not in mesh.vertex_attributes
    actual = _array(doc, blob, attrs["COLOR_0"], 3)
    expected = (
        np.tile([0.001 / 12.92, 0.21404114, 0.73884472], (len(mesh.vertices), 1))
        if input_space == "srgb"
        else rgb
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    np.testing.assert_array_equal(
        _array(doc, blob, attrs["POSITION"], 3), mesh.vertices
    )
    reference = Image.new("RGBA", (64, 64))
    reference.paste((0, 0, 0, 255), (8, 8, 56, 56))
    _, images = audit_appearance(glb, reference)
    pixel = images["raw_front"].getpixel((30, 30))
    assert pixel == ((0, 128, 223) if input_space == "srgb" else (3, 188, 240))


def test_invalid_vertex_samples_fail_before_export():
    mesh = trimesh.creation.box()
    with pytest.raises(ValueError, match="per vertex"):
        adapter._colored_glb(mesh, np.zeros((2, 3)), "srgb")
    with pytest.raises(ValueError, match="finite"):
        adapter._colored_glb(mesh, np.full((len(mesh.vertices), 3), np.nan), "srgb")
    with pytest.raises(ValueError, match="color space"):
        adapter._colored_glb(mesh, np.zeros((len(mesh.vertices), 3)), "unknown")
