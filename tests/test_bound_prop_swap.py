from pathlib import Path

import pytest

from text2model_forge.asset_language.biped import preview
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.props import replace_prop
from text2model_forge.asset_language.syntax import parse_patch, read
from text2model_forge.asset_language.timing import _unpack_glb


def test_replace_only_the_rigid_prop_and_preserve_the_clip():
    program = read(Path(__file__).resolve().parents[1] / "examples/asset-language/armour/start.forge")
    patch = parse_patch(f"from {program.revision}\nshape weapon mace")
    edited = apply(program, patch)
    source, _ = preview(program)
    donor, _ = preview(edited)
    result, report = replace_prop(program, patch, source, donor, edited, "weapon")
    before, binary = _unpack_glb(source)
    after, new_binary = _unpack_glb(result)
    assert report["original_animation_preserved"]
    assert new_binary.startswith(binary)
    assert before["animations"] == after["animations"]
    source_node = next(n for n in before["nodes"] if n["name"] == "weapon")
    target_node = next(n for n in after["nodes"] if n["name"] == "weapon")
    assert source_node["mesh"] != target_node["mesh"]
    assert before["skins"] == after["skins"]
    with pytest.raises(ValueError, match="donor"):
        replace_prop(program, patch, source, source, edited, "weapon")
