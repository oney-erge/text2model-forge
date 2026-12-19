"""The heavy kit is opt-in and keeps the axe, shield, beard and cape on their mounts."""

from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.armour_design import ArmourDesign
from text2model_forge.asset_language.biped import preview
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import parse_patch, read
from text2model_forge.asset_language.timing import _accessor, _unpack_glb

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/asset-language/armour"


def test_warrior_mounts_and_walk():
    program = read(EXAMPLE / "warrior.forge")
    data, report = preview(program)
    doc, buf = _unpack_glb(data)
    nodes = doc["nodes"]
    ids = {n["name"]: i for i, n in enumerate(nodes)}
    (clip,) = doc["animations"]
    channels = {nodes[c["target"]["node"]]["name"]: c for c in clip["channels"]}
    assert set(report["parts"]) == {p.id for p in program.parts}
    for part, parent in [
        ("weapon", "hand_right"),
        ("shield", "forearm_left"),
        ("helmet", "head"),
        ("beard", "head"),
        ("pauldrons", "body"),
    ]:
        assert ids[part] in nodes[ids[parent]]["children"]
        assert "skin" not in nodes[ids[part]]
        assert part not in channels
    assert "hand_right" in channels and "forearm_left" in channels
    assert "left_eye" in ids and "right_eye" in ids
    assert doc["skins"][0]["joints"] == [ids[f"mantle_{i}"] for i in range(7)]
    sampler = clip["samplers"][channels["body"]["sampler"]]
    seconds = _accessor(doc, buf, sampler["input"], "SCALAR").ravel()
    positions = _accessor(doc, buf, sampler["output"], "VEC3")
    np.testing.assert_allclose(seconds, np.arange(121) / 60, atol=1e-6)
    np.testing.assert_allclose(positions[-1] - positions[0], [0, 0, 0.9])
    axe = nodes[ids["weapon"]]
    assert axe["translation"] == [0, 0, 0]
    blades = [
        _accessor(doc, buf, p["attributes"]["POSITION"], "VEC3")
        for p in doc["meshes"][axe["mesh"]]["primitives"]
        if doc["materials"][p["material"]]["name"] == "weapon"
    ]
    points = np.vstack(blades)
    assert points[:, 0].min() < -0.25 and points[:, 0].max() > 0.25
    assert points[:, 1].min() > 0.4


def test_repaint_changes_only_the_pauldrons():
    p = read(EXAMPLE / "warrior.forge")
    change = parse_patch(f"from {p.revision}\npaint pauldrons #7252A7")
    before, first = _unpack_glb(preview(p)[0])
    after, second = _unpack_glb(preview(apply(p, change))[0])
    assert first == second
    assert before["nodes"] == after["nodes"]
    assert [
        a["name"]
        for a, b in zip(before["materials"], after["materials"], strict=True)
        if a != b
    ] == ["pauldrons"]


def test_heavy_kit_uses_explicit_shapes_and_preserves_old_defaults():
    original = read(EXAMPLE / "start.forge")
    design = ArmourDesign(
        supported=True,
        armour="#195568",
        face="beard",
        hair_or_mask="#A13B1C",
        helmet="horned",
        cape="#244DC2",
        shield="#12616A",
        weapon="sword",
        actions=[{"action": "walk", "seconds": 2}],
    )
    assert design.program(original.brief) == original
    heavy = ArmourDesign(
        supported=True,
        armour="#2C4057",
        heavy_plate=True,
        face="war_mask",
        hair_or_mask="#384C68",
        helmet="great_horns",
        ram_pauldrons="#99253A",
        braided_beard="#AF3B15",
        cape="#B31935",
        cape_style="flared",
        shield="#99253A",
        shield_style="knotwork",
        weapon="axe",
        actions=design.actions,
    )
    warrior = read(EXAMPLE / "warrior.forge")
    assert heavy.program(warrior.brief).parts == warrior.parts
    with pytest.raises(ValueError, match="requires a visor"):
        heavy.program("An open face")
    bad = parse_patch(f"from {warrior.revision}\nshape head beard")
    with pytest.raises(ValueError, match="already includes"):
        preview(apply(warrior, bad))
