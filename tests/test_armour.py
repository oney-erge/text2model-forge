"""Check the editable biped, its failure modes and reproducible undo."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.armour_design import ArmourDesign, ask_kit
from text2model_forge.asset_language.biped import preview
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import parse, parse_patch, read
from text2model_forge.asset_language.timing import _accessor, _unpack_glb
from text2model_forge.cli import main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/asset-language/armour"
DEMO = runpy.run_path(str(ROOT / "scripts/armour_demo.py"))


def test_replay_and_undo_all_revisions(tmp_path):
    dest = tmp_path / "demo"
    versions = DEMO["run"](dest)
    assert len({v["sha256"] for v in versions}) == 6
    assert versions[1]["changed"] == ["paint/cloth"]
    assert versions[2]["changed"] == ["mesh/weapon"]
    assert versions[3]["changed"] == versions[4]["changed"] == ["clip/vanguard"]
    assert len({v["fingerprints"]["mesh/left_eye"] for v in versions}) == 1
    assert len({v["fingerprints"]["mesh/head"] for v in versions}) == 1
    assert json.loads((dest / "history.json").read_text())["reversible"]
    with pytest.raises(FileExistsError):
        DEMO["run"](dest)


def test_export_tracks_and_attachments():
    p = read(EXAMPLE / "start.forge")
    for i in range(1, 6):
        p = apply(p, parse_patch((EXAMPLE / f"{i}.edit").read_text()))
    data, report = preview(p)
    doc, buf = _unpack_glb(data)
    ids = {n["name"]: i for i, n in enumerate(doc["nodes"])}
    assert ids["weapon"] in doc["nodes"][ids["hand_right"]]["children"]
    assert ids["shield"] in doc["nodes"][ids["forearm_left"]]["children"]
    assert len(doc["skins"][0]["joints"]) == 7
    clip = doc["animations"][0]
    for channel in clip["channels"]:
        index = channel["target"]["node"]
        assert index not in (ids["weapon"], ids["shield"])
        sampler = clip["samplers"][channel["sampler"]]
        times = _accessor(doc, buf, sampler["input"], "SCALAR").ravel()
        assert len(times) == 221 and np.all(np.diff(times) > 0)
        if index == ids["body"]:
            xyz = _accessor(doc, buf, sampler["output"], "VEC3")
            assert xyz[160, 2] == pytest.approx(0.9)
            assert np.max(xyz[:161, 1]) < 0.75
            assert xyz[190, 1] - xyz[0, 1] == pytest.approx(0.331578, abs=1e-5)
            np.testing.assert_allclose(xyz[160], xyz[-1])
    assert [i["action"] for i in report["intervals"]] == ["walk", "jump"]


@pytest.mark.parametrize(
    "edit",
    [
        "shape weapon flail",
        "socket shield head",
        "shape helmet antennae",
        "paint cape red",
        "shape head cyclops",
    ],
)
def test_unsupported_edits_do_not_produce_a_preview(edit):
    p = read(EXAMPLE / "start.forge")
    with pytest.raises(ValueError):
        preview(apply(p, parse_patch(f"from {p.revision}\n{edit}")))


def test_second_character_and_optional_parts():
    p = parse("""asset 1 scout "A stationary sentry"
part body skin - - plate #692967
part head skin body neck visor #525467
part weapon rigid_held body hand_right flamberge #b8c3cf""")
    data, report = preview(p)
    doc, _ = _unpack_glb(data)
    assert "skins" not in doc and "animations" not in doc
    assert set(report["parts"]) == {"head", "body", "weapon"}
    assert not report["clip"]

    data, report = preview(read(EXAMPLE / "sentry.forge"))
    doc, buf = _unpack_glb(data)
    assert "skins" not in doc and len(doc["animations"]) == 1
    assert [i["action"] for i in report["intervals"]] == ["jump", "wait", "walk"]
    body = next(i for i, node in enumerate(doc["nodes"]) if node["name"] == "body")
    clip = doc["animations"][0]
    channel = next(c for c in clip["channels"] if c["target"] == {"node": body, "path": "translation"})
    positions = _accessor(doc, buf, clip["samplers"][channel["sampler"]]["output"], "VEC3")
    assert positions[30, 1] - positions[0, 1] > 0.3
    assert np.allclose(positions[60:91], positions[0])
    assert positions[-1, 2] == pytest.approx(0.9)


def test_proposal_cannot_replace_weapon_attachment():
    class Model:
        def request(self, *, response_model, **kwargs):
            choices = response_model.model_json_schema()["properties"]["operation"][
                "enum"
            ]
            assert choices == ["unsupported", "shape weapon mace"]
            return response_model(operation=choices[1], value="")

    p = read(EXAMPLE / "start.forge")
    patch = ask_kit(p, "Make the sword a mace.", Model(), "test")
    child = apply(p, patch)
    assert next(x for x in child.parts if x.id == "weapon").socket == "hand_right"
    with pytest.raises(ValueError, match="stale"):
        apply(child, patch)


def test_face_visibility_and_unsupported_intent():
    spec = ArmourDesign(
        supported=True,
        armour="#aabbcc",
        face="visor",
        hair_or_mask="#785330",
        helmet="none",
        cape=None,
        shield=None,
        weapon="none",
        actions=[],
    )
    assert spec.program("An open face").parts[1].shape == "beard"
    with pytest.raises(ValueError, match="conflicting"):
        spec.program("An open face, a closed visor")
    spec.supported = False
    with pytest.raises(ValueError, match="outside"):
        spec.program("A dragon with four wings")


def test_kit_cli_is_non_destructive(tmp_path, capsys):
    path = tmp_path / "guard.glb"
    command = [
        "program",
        "preview",
        "--armour",
        str(EXAMPLE / "start.forge"),
        "--out",
        str(path),
    ]
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "unreviewed preview"
    data = path.read_bytes()
    assert main(command) == 2
    assert path.read_bytes() == data
