"""Exercise the Forge grammar, solver, inspector and actual GLB writer together."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.anatomy_studio import LABELS, evaluate
from text2model_forge.asset_language.anatomy_motion import build, solve
from text2model_forge.asset_language.anatomy_preview import preview_glb
from text2model_forge.asset_language.link_clearance import link_distance
from text2model_forge.asset_language.program import apply, compile_program
from text2model_forge.asset_language.syntax import ask, exact_edit, expanded_source, parse, parse_patch
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb

ROOT = Path(__file__).parents[1]/"examples/asset-language/anatomy"


def source(name):
    return (ROOT/f"{name}.forge").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", LABELS)
def test_export_editor_round_trip(name):
    code = source(name)
    program = parse(code)
    assert parse(expanded_source(program)).revision == program.revision
    request = {"id": name, "code": code}
    result = evaluate(request)
    assert result["report"]["audit"]["passed"]
    assert not result["report"]["visual_approval"]
    assert result["preview"]["frames"] == result["report"]["frames"]
    assert evaluate(request, export=True).startswith(b"glTF")


def test_scoped_pose_edits_preserve_chain_and_cache():
    code = source("hand")
    program = parse(code)
    assert exact_edit(program, "set fan in spread to 50%") == parse_patch(
        f"from {program.revision}\ndrive spread fan .5")
    child = apply(program, ask(program, "set fan in spread to 50%", None, None))
    change = compile_program(child, program)
    assert {"rig/body", "bind/body", "shape/body", "paint/body"} <= set(change["reuse"])
    assert {"motion/spread", "motion/release", "export"} <= set(change["build"])
    result = evaluate({"id": "hand", "code": code, "command": "set fan in spread to 50% and rate lock 0.8"})
    assert "chain wrist index" in result["source"]
    assert result["report"]["phases"][0]["commands"]["fan"] == .5
    assert parse(result["source"]).phases[2].rate == .8
    with pytest.raises(ValueError, match="stale"):
        apply(child, exact_edit(program, "rate lock 0.8"))
    with pytest.raises(ValueError, match="unknown control"):
        exact_edit(program, "set lost in fold to 20%")


def test_model_only_sees_named_phases_and_valid_controls():
    class Client:
        def request(self, response_model, messages, **kwargs):
            data = json.loads(messages[1]["content"])
            assert "grasp" in data["controls"] and "points" not in data
            return response_model(phase="close", control="grasp", value=.6)

    a, b = [parse(source(name)) for name in ["gripper", "claw"]]
    assert a.phases == b.phases
    for model in (a, b):
        child = apply(model, ask(model, "close the jaws a bit less", Client(), "local"))
        assert solve(child)[2]["phases"][0]["commands"]["grasp"] == .6


def test_geometry_rules_and_limits():
    text = source("gripper")
    r = solve(parse(text))[2]
    assert r["clearances"][0]["measured_mm"] == pytest.approx(47)
    assert [a["axis_source"] for a in r["axes"]] == ["geometric"]*3
    assert np.allclose(r["axes"][0]["axis"], [0., 1., 0.])
    with pytest.raises(ValueError, match="degenerate"):
        solve(parse(text.replace("hub,jaw_r,base", "hub,jaw_l,jaw_r")))
    with pytest.raises(ValueError, match="unknown point"):
        parse(text.replace("hub,jaw_r,base", "hub,jaw_l,missing"))
    with pytest.raises(ValueError, match="dependent"):
        solve(parse(text+"hinge hub extra y -1 1 1\n"))
    with pytest.raises(ValueError, match="shared interval"):
        parse(text.replace("grasp 0.75", "grasp -0.2"))


def test_constraints_change_checks_only_and_block_clipping():
    code = source("hand")
    old = parse(code)
    _, _, report = solve(old)
    assert min(c["measured_mm"] for c in report["clearances"]) > 11
    changed = parse(code.replace("clearance 10", "clearance 12"))
    plan = compile_program(changed, old)
    assert "contacts" in plan["build"] and "rig/body" in plan["reuse"]
    for p in [changed, parse(code.replace("sweep -0.48", "sweep 0.7"))]:
        with pytest.raises(ValueError, match="centerline clearance"):
            solve(p)


def test_exact_link_minima_handle_skew_parallel_and_point_cases():
    a, b, c, d = np.array([
        [[0,0,0], [1,0,0], [.333,-1,0], [.333,1,0]],
        [[0,0,0], [1,0,0], [.333,-1,2], [.333,1,2]],
        [[0,0,0], [1,0,0], [3,0,0], [4,0,0]],
        [[0,0,0], [0,0,0], [0,1,0], [0,1,0]],
    ], dtype=float).transpose(1,0,2)
    assert np.allclose(link_distance(a,b,c,d), [0.,2.,2.,1.])


def test_unreachable_and_pinned_goals_are_not_silently_accepted():
    for target in [source("reach").replace("115,65", "950,65"),
                   source("reach").replace("pose pick 1.1", "pose pick 1.1 yaw 0 flex 0")]:
        with pytest.raises(ValueError, match="unreachable"):
            solve(parse(target))
    r = solve(parse(source("sphere")))[2]
    goals = r["phases"][0]["targets"]
    assert len(goals) == 3
    assert max(t["error_mm"] for t in goals) < .002
    assert min(t["min_chain_gap_mm"] for t in goals) >= 0.
    with pytest.raises(ValueError, match="approach crosses"):
        solve(parse(source("sphere").replace("0,56,112", "0,66,112")))


def test_capture_is_measured_and_single_pose_cannot_calibrate():
    data = json.loads((ROOT/"finger.json").read_bytes())
    program = parse(source("finger"))
    _, _, report = solve(program, data)
    assert len(report["calibration"]) == 3
    assert report["phases"][0]["timing"]["flex"]["max_relative_error"] < .05
    assert all(a["axis_source"] == "measured" for a in report["axes"])
    with pytest.raises(ValueError, match="complete rest"):
        solve(program, {**data, "frames": data["frames"][:1]})
    with pytest.raises(ValueError, match="observations"):
        solve(program)


def test_bake_on_real_skin_preserves_geometry_and_checks_bones(tmp_path):
    rig, clip, _ = solve(parse(source("gripper")))
    doc, blob = _unpack_glb(preview_glb(rig, clip))
    doc.pop("animations")
    skin = _pack_glb(doc, blob)
    code = source("gripper")
    for p in parse(code).anatomy.points:
        code = "\n".join(line.rsplit(" ",1)[0]+" @"+p.id if line.startswith(f"point {p.id} ")
                          else line for line in code.splitlines())+"\n"
    code += "hinge hub tilt x -30 30 15\n"
    output = tmp_path/"bake"
    result = build(parse(code.replace("roll 1","roll 1 tilt .4")), output, skin=skin)
    after, data = _unpack_glb((output/"asset.glb").read_bytes())
    assert data.startswith(blob)
    for field in ("meshes", "skins", "materials", "nodes"):
        assert after[field] == doc[field]
    assert result["binding"]["max_position_mm"] < .001
    assert result["binding"]["max_rotation_rad"] < 1.e-5
    for field, name in [("asset","asset.glb"),("rig","rig.json"),("clip","motion.npz")]:
        assert hashlib.sha256((output/name).read_bytes()).hexdigest() == result[field+"_sha256"]
    with pytest.raises(ValueError, match="unique matching"):
        build(parse(code.replace("@pad_l","@missing")), tmp_path/"bad", skin=skin)
    with pytest.raises(ValueError, match="differs from skin"):
        build(parse(code.replace("jaw_l hub","jaw_l base")), tmp_path/"bad", skin=skin)
