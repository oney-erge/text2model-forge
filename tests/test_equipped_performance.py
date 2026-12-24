"""Equipment, motion and measured delivery remain independently editable."""
from argparse import ArgumentParser

import pytest

from scripts.handling_studio import checked_garment
from text2model_forge.asset_language.cli import register, _run
from text2model_forge.asset_language.performance import _bind, _parse, binding_program, describe_performance
from text2model_forge.asset_language.syntax import parse
from text2model_forge.asset_language.program import SHAPE_PROFILE
from text2model_forge.asset_language.rigid_shapes import make_prop
from text2model_forge.asset_language.timing import _unpack_glb

ACTOR = """asset 1 scout 'Cartographer'
part model skin - - 'A traveler with a hat' reference
part item rigid_held model hand_l axe steel
part cloak cloth model chest 'Shoulder-pinned cape' '#963310'
"""
SWING = """performance 1
require edge.max 4 deg
require cloth.stretch 16 pct
require sole.height 2 mm
grip
strike reach 1.35
wait still 0.6
track still cape cloth.back m/s2 0 0 .4 2 1 0
release
"""


def test_equipment_compiles_into_a_reusable_binding_and_a_deferred_garment(tmp_path):
    parser = ArgumentParser()
    register(parser.add_subparsers())
    actor, neutral = tmp_path/"actor.forge", tmp_path/"bind.forge"
    actor.write_text(ACTOR)
    prepare = parser.parse_args(["program", "perform", str(actor), "--prepare", str(neutral)])
    assert _run(prepare)["actor"] == "scout"
    with pytest.raises(FileExistsError):
        _run(prepare)
    bound = parse(neutral.read_text())
    assert [p.kind for p in bound.parts] == ["skin", "rigid_held"]
    assert bound == binding_program(parse(ACTOR))
    recipe, _ = _parse(SWING)
    program = _bind(bound, recipe, design=parse(ACTOR))
    assert program.phases[0].target == "item"
    assert program.phases[1].target == "model"
    assert program.tracks[0].part == "cloak"
    assert program.parts[-1].socket == "chest"
    repainted = _bind(bound, recipe, design=parse(ACTOR.replace("#963310", "#005599")))
    assert repainted.parts[-1].paint == "#005599"
    for change in [("axe", "mace"), ("hand_l", "hand_r"), ("hat", "hood")]:
        with pytest.raises(ValueError, match="rebuild"):
            _bind(bound, recipe, design=parse(ACTOR.replace(*change)))


def test_named_tool_in_directions_is_checked_against_actual_actor():
    directions = "grip the axe, swing my axe for 1.2 seconds, then drop it"
    assert describe_performance(directions, actor=ACTOR)["seconds"] == 1.2
    with pytest.raises(ValueError, match="requested axe"):
        describe_performance(directions, actor=ACTOR.replace("axe", "mace"))
    with pytest.raises(ValueError):
        describe_performance("Grip, swing the planet, release", actor=ACTOR)


@pytest.mark.parametrize("change", [("chest", "hip"), ("cape", "belt"), ("#963310", "blue"),
                                     ("hand_l", "chest")])
def test_the_actor_cannot_declare_a_missing_actuator(change):
    with pytest.raises(ValueError):
        binding_program(parse(ACTOR.replace(*change)))


def test_optional_limits_round_trip_and_require_matching_physical_evidence():
    info = describe_performance(SWING, actor=ACTOR)
    assert describe_performance(info["score"], actor=ACTOR)["score"] == info["score"]
    assert [r["limit"] for r in info["constraints"][-3:]] == [4, 16, 2]
    with pytest.raises(ValueError, match="cutting edge"):
        describe_performance(SWING, actor=ACTOR.replace("axe", "mace"))
    with pytest.raises(ValueError, match="requires a strike"):
        describe_performance(SWING.replace("strike", "wait"))
    no_cape = ACTOR.partition("part cloak")[0]
    with pytest.raises(ValueError, match="cape"):
        describe_performance(SWING, actor=no_cape)
    with pytest.raises(ValueError, match="garment"):
        describe_performance(SWING.partition("track")[0]+"release", actor=no_cape)
    for wrong in ("17 mm", "21 pct", "-1 pct", "nan pct"):
        with pytest.raises(ValueError):
            describe_performance(SWING.replace("16 pct", wrong), actor=ACTOR)


@pytest.mark.parametrize("shape", list(SHAPE_PROFILE))
def test_every_rigid_primitive_has_a_portable_pbr_material(shape):
    doc, _ = _unpack_glb(make_prop(shape, 1.))
    mesh, = doc["meshes"]
    for prim in mesh["primitives"]:
        assert {"NORMAL","COLOR_0","POSITION"} <= prim["attributes"].keys()
        material = doc["materials"][prim["material"]]
        assert material["name"]
        assert {"metallicFactor","roughnessFactor"} <= material["pbrMetallicRoughness"].keys()


def test_unity_cannot_lose_the_cape_or_change_its_attachment():
    cape = dict(passed=True, part="drape", sha256="a", vertices=143, morph_targets=340, collar=dict(pins=11))
    receipt = dict(cape=cape, asset_sha256="a")
    cloth = dict(name="drape", vertices=143, shapes=340, fixedVertices=11, peakTravel=.4)
    checked_garment(receipt, dict(cloth=[cloth]))
    for garment in ([], [dict(cloth, fixedVertices=1)], [dict(cloth, peakTravel=0)], [dict(cloth, shapes=0)]):
        with pytest.raises(ValueError):
            checked_garment(receipt, dict(cloth=garment))
