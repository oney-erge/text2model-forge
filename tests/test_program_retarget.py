"""A reusable movement binds by role, with an independent target appearance."""

import json
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.motion_score import sample_program
from text2model_forge.asset_language.retarget import bound_program, fingerprint, retarget
from text2model_forge.asset_language.syntax import expanded_source, parse, read
from text2model_forge.cli import main

SCORE = """asset 1 guard "Defend a doorway"
part actor skin - - human blue
part edge rigid_held actor hand_r sword steel
part coat cloth actor chest linen blue
phase approach walk actor 2 .8 "Walk forward"
phase cut swing edge 1.4 1.2 "Cut across the chest"
phase wait wait actor .5 1 "Hold"
motion edge auto
beat cut load .28 grip .8 .3 .1 aim .2 -.4 .9 turn -25 sink .06 lean 5
track cut edge aim.pitch deg 0 0 .45 -14 1 0
track cut actor head.pitch deg 0 0 .4 3 1 0
track cut coat cloth.left m/s2 0 0 .33 -4 1 0
"""
TARGET = f"""asset 1 sentinel "Silver sentinel"
reference {"7"*64}
part edge skin - - "armoured sentry" green
protect edge closed_helmet
part mantle cloth edge shoulders silk gold
part actor rigid_held edge hand_l flamberge brass
phase idle wait edge 2 1 "Stay still"
motion actor sword
track idle edge head.yaw deg 0 0 .4 25 1 0
"""


def test_retarget_swapped_ids_opposite_hand_and_cape_preserves_expanded_trajectory():
    source, target = parse(SCORE), parse(TARGET)
    result = retarget(source, target)
    assert result.parts == target.parts and result.reference_sha256 == target.reference_sha256
    assert (result.asset, result.brief) == (target.asset, target.brief)
    assert [p.target for p in result.phases] == ["edge", "actor", "edge"]
    assert result.motion.part == "actor" and result.motion.beats == source.motion.beats
    assert [t.part for t in result.tracks] == ["actor", "edge", "mantle"]
    assert [(t.channel, t.unit, t.keys) for t in result.tracks] == [
        (t.channel, t.unit, t.keys) for t in source.tracks
    ]
    assert source.revision != result.revision
    assert fingerprint(result) == fingerprint(source) == fingerprint(parse(expanded_source(result)))
    times = np.linspace(0., source.motion_phases()[1], 501)
    poses = sample_program(result, times)
    for channel, expected in sample_program(source, times).items():
        np.testing.assert_array_equal(poses[channel], expected)
    assert source == parse(SCORE) and target == parse(TARGET)


def test_cli_writes_exact_sparse_source_once(tmp_path, capsys):
    score, target, out = [tmp_path / name for name in ("score.forge", "target.forge", "new.forge")]
    score.write_text(SCORE, encoding="utf-8")
    target.write_text(TARGET, encoding="utf-8")
    args = ["program", "retarget", str(score), str(target), "--out", str(out)]
    assert main(args) == 0
    receipt = json.loads(capsys.readouterr().out)
    result = read(out)
    assert result == retarget(read(score), read(target))
    assert receipt["revision"] == result.revision
    assert receipt["movement_sha256"] == fingerprint(read(score))
    assert receipt["roles"]["target"] == {"body": "edge", "cloth": "mantle", "weapon": "actor"}
    assert len(result.motion.beats) == 1
    assert main(args) == 2
    assert read(out) == result


def test_uncontrolled_cape_can_be_added_without_changing_score():
    score = read(Path("examples/asset-language/armour/plate-tracks.forge"))
    target = parse(TARGET.split("phase ")[0])
    result = retarget(score, target)
    assert result.parts == target.parts and result.motion.beats == []
    assert fingerprint(result) == fingerprint(score)
    bound = bound_program(result)
    assert bound.phases[1].words == "Swing the sword with the left hand"
    assert result.phases[1].words == score.phases[1].words == "Swing the sword with the right hand"
    assert bound.revision != result.revision and fingerprint(bound) == fingerprint(result)
    assert bound_program(bound) == bound


def test_hand_binding_preserves_unrelated_directions_and_other_actions():
    text = SCORE.replace("Walk forward", "Walk toward the left hand gate")
    text = text.replace("Cut across the chest", "Left-handed cut to the left, then turn right")
    score = parse(text)
    view = bound_program(score)
    assert view.phases[0].words == score.phases[0].words
    assert view.phases[1].words == "Right-handed cut to the left, then turn right"
    assert fingerprint(score) == fingerprint(view)
    with pytest.raises(ValueError, match="both hands"):
        bound_program(parse(text.replace("turn right", "draw with right hand")))


@pytest.mark.parametrize("old,new", [
    ("swing edge 1.4 1.2", "swing edge 1.4 1.1"),
    ("load .28", "load .30"),
    ("-14 1 0", "-13 1 0"),
    (".33 -4", ".33 -6"),
    ("head.pitch deg 0 0 .4 3", "head.pitch deg 0 0 .4 4"),
])
def test_semantic_fingerprint_detects_pose_and_nonweapon_edits(old, new):
    assert fingerprint(parse(SCORE)) != fingerprint(parse(SCORE.replace(old, new)))


@pytest.mark.parametrize("text,reason", [
    (TARGET + "part extra rigid_held edge hand_r sword steel\n", "ambiguous weapon"),
    (TARGET + "part silk cloth edge shoulders silk red\n", "ambiguous cloth"),
    (TARGET.replace("part mantle cloth edge shoulders silk gold\n", ""), "missing target cloth"),
    (TARGET.split("phase ")[0].replace("hand_l", "waist"), "hand_l or hand_r"),
    (TARGET.split("phase ")[0].replace("flamberge", "mace"), "same effective weapon profile"),
    (TARGET.split("phase ")[0].replace("flamberge", "axe"), "supported weapon"),
    (TARGET.split("part actor")[0], "missing held weapon"),
    ('asset 1 chest "box"\npart shell static - - chest brown', "skin root"),
])
def test_ambiguous_or_incompatible_roles_fail(text, reason):
    with pytest.raises(ValueError, match=reason):
        retarget(parse(SCORE), parse(text))


def test_missing_or_invalid_source_score_fails_before_transfer():
    with pytest.raises(ValueError, match="motion declaration"):
        retarget(parse(SCORE.split("motion ")[0]), parse(TARGET))
    broken = SCORE.split("beat ")[0] + "beat cut start 0 grip .8 .3 .1 aim .2 -.4 .9 turn -25 sink .06 lean 5"
    with pytest.raises(ValueError, match="discontinuous weapon"):
        retarget(parse(broken), parse(TARGET))
