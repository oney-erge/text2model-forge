"""Small examples are executable contracts for authors and model clients."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from text2model_forge.asset_language.assembly import from_spec, inventory
from text2model_forge.asset_language.blockout import preview
from text2model_forge.asset_language.program import (
    Program,
    Proposal,
    apply,
    compile_program,
)
from text2model_forge.asset_language.runtime import Interval, Selection, execute
from text2model_forge.asset_language.syntax import ask, parse, parse_patch, read
from text2model_forge.asset_language.timing import _unpack_glb
from text2model_forge.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/asset-language"


def change(name):
    return parse_patch((EXAMPLES / (name + ".edit")).read_text())


@pytest.mark.parametrize("file", list(EXAMPLES.glob("*.forge")))
def test_examples_roundtrip(file):
    a = read(file)
    b = parse(a.model_dump_json(indent=4))
    assert a.revision == b.revision
    report = compile_program(b)
    assert report["status"] == "intent_only"
    assert all(p["confidence"] == 0 for p in report["parts"])
    phases = a.performance("a" * 64).phases
    assert phases[0].start_fraction == 0 and phases[-1].end_fraction == 1


def test_scope_and_parent():
    source = read(EXAMPLES / "traveller.forge")
    red = apply(source, change("red-cape"))
    assert compile_program(red, source)["build"] == ["paint/cape", "export", "inspect"]
    with pytest.raises(ValueError, match="stale"):
        apply(red, change("red-cape"))
    mace = compile_program(apply(source, change("mace")), source)
    assert "rig/body" in mace["reuse"] and "contacts" in mace["build"]
    flail = compile_program(apply(source, change("flail")), source)
    assert "simulate/chain" in flail["build"] and "bind/weight" in flail["build"]
    assert flail["protected"] == {"head": ["left_eye", "right_eye"]}
    sequence = apply(source, change("sequence"))
    assert [s.action for s in sequence.phases] == ["walk", "stop", "jump"]
    assert sequence.performance("0" * 64).duration_seconds == pytest.approx(2 / 0.75 + 0.6 + 1.2)


def test_motion_handoff_keeps_action_and_target_even_with_the_same_words():
    from text2model_forge.articulation.contracts import MotionProgram

    flight = read(EXAMPLES / "flight" / "dragon.forge")
    walk = apply(flight, parse_patch((EXAMPLES / "flight" / "walk-only.edit").read_text()))
    other = walk.model_dump()
    other["phases"][0]["action"] = "wait"
    wait = Program.model_validate(other)
    first, second = (p.performance("a" * 64) for p in (walk, wait))
    assert first != second
    assert first.phases[0].name == second.phases[0].name == "crossing"
    assert first.phases[0].intent.action == "walk"
    assert second.phases[0].intent.action == "wait"
    assert first.phases[0].intent.target == "body"
    assert first.phases[0].intent.checks == ["forward travel", "alternating support", "stance slip"]
    assert MotionProgram.model_validate_json(first.model_dump_json()) == first


@pytest.mark.parametrize(
    "bad",
    [
        "paint ghost red",
        "remove head",
        "rate approach inf",
        "rate leap 2",
        "put head skin hat neck face gold",
        "socket head 'wrong name'",
        "paint cape navy",
        "approve D9",
        "sequence\nphase open open body 2 1 'open'",
        "sequence\nphase jump jump body nan 1 'jump'",
    ],
)
def test_invalid_edits_preserve_original(bad):
    doc = read(EXAMPLES / "traveller.forge")
    old = doc.model_dump()
    with pytest.raises(ValueError):
        apply(doc, parse_patch("from " + doc.revision + "\n" + bad))
    assert old == doc.model_dump()


def test_model_is_a_proposer():
    doc = read(EXAMPLES / "traveller.forge")

    class Client:
        def request(self, **kwargs):
            assert kwargs["response_model"].__name__ == "EditIntent"
            context = json.loads(kwargs["messages"][1]["content"])
            assert "brief" not in context and len(context["parts"]) == 6
            return kwargs["response_model"](op="paint", target="cape", value="#b51d32")

    result = ask(doc, "Make the cape red", Client(), "local")
    assert result == change("red-cape")
    with pytest.raises(ValidationError):
        Proposal.model_validate({"edits": [], "unresolved": "no joint", "path": "old.glb"})


def test_preview_and_bound_edits():
    doc = read(EXAMPLES / "chest.forge")
    data, info = preview(doc)
    raw, _ = _unpack_glb(data)
    assert raw["nodes"][1]["children"] == [2]
    assert raw["animations"][0]["channels"][0]["target"] == {"path": "rotation", "node": 1}
    material = Selection(
        kind="material", revision=doc.revision, source_sha256=info["source_sha256"], part="lid", mesh=1, primitive=0
    )
    edited, receipt = execute(doc, material, data, patch=change("red-lid"))
    assert receipt["receipt"]["animations_preserved"] and data != edited
    with pytest.raises(ValueError, match="identify"):
        execute(doc, material.model_copy(update={"mesh": 0}), data, patch=change("red-lid"))
    with pytest.raises(ValueError, match="stale"):
        execute(doc, material, edited, patch=change("red-lid"))
    new = Program.model_validate(receipt["program"])
    bound = Interval(
        kind="interval",
        phase="lift",
        revision=new.revision,
        source_sha256=receipt["receipt"]["result_sha256"],
        clip="chest",
        start_s=0,
        end_s=1,
    )
    slower, result = execute(new, bound, edited, patch=parse_patch(f"from {new.revision}\nrate lift 0.5"))
    assert result["binding"]["end_s"] == 2 and slower != edited
    assert result["receipt"]["seconds"] == pytest.approx([2.75, 3.75])


def test_no_simulation_faked():
    with pytest.raises(ValueError, match="rigid"):
        preview(read(EXAMPLES / "traveller.forge"))
    static = parse('asset 1 block "A closed box"\npart base static - - box #ffeecc\nbox base 0 0 0 0 0 0 1 1 1')
    assert "animations" not in _unpack_glb(preview(static)[0])[0]


def test_plain_language_uses_derived_hinge_and_exact_paint(tmp_path, monkeypatch, capsys):
    from text2model_forge.asset_language import cli

    class Local:
        def request(self, **options):
            model = options["response_model"]
            if model.__name__ == "EditIntent":
                assert set(model.model_json_schema()["properties"]) == {"target"}
                return model(target="lid")
            return model(
                asset="case",
                kind="box",
                width_m=0.6,
                height_m=0.4,
                depth_m=0.5,
                thickness_m=0.04,
                base_color="#88452b",
                lid_color="#4169e1",
                actions=[{"action": a, "seconds": 1, "words": a} for a in ("open", "wait", "close")],
            )

    monkeypatch.setattr(cli, "_model", lambda: (Local(), "fixture"))
    program = tmp_path / "case.json"
    assert main(["program", "draft", "open and close a box", "--blockout", "--out", str(program)]) == 0
    parsed = read(program)
    assert parsed.parts[1].box.pivot == (0.0, 0.4, -0.25)
    assert parsed.parts[0].shape == "open box"
    exported, info = preview(parsed)
    assert [v["end_s"] for v in info["intervals"]] == [1, 2, 3]
    assert len(_unpack_glb(exported)[0]["meshes"]) == 2
    proposal = ask(parsed, "Make lid red #b51d32", Local(), "fixture")
    assert apply(parsed, proposal).parts[1].paint == "#b51d32"
    capsys.readouterr()
    assert main(["program", "schema"]) == 0
    assert "patch" in json.loads(capsys.readouterr().out)


def test_draft_must_specify_owner_even_when_null():
    from text2model_forge.asset_language.program import Draft

    draft = read(EXAMPLES / "chest.forge").model_dump()
    del draft["parts"][1]["parent"]
    with pytest.raises(ValidationError):
        Draft.model_validate(draft)


def test_proposal_cannot_publish_or_invent_an_id():
    class Local:
        def request(self, **options):
            return options["response_model"](target="invented")

    with pytest.raises(ValueError):
        ask(read(EXAMPLES / "traveller.forge"), "Make it #112233", Local(), "fixture")


def test_cli_no_overwrite(tmp_path, capsys):
    target = tmp_path / "test.glb"
    cmd = ["program", "preview", str(EXAMPLES / "chest.forge"), "--out", str(target)]
    assert main(cmd) == 0
    before = target.read_bytes()
    assert json.loads(capsys.readouterr().out)["intervals"][-1]["end_s"] == 2.75
    assert main(cmd) == 2 and target.read_bytes() == before


def test_inventory_does_not_infer_success_from_a_file():
    from test_studio import footman_spec

    spec = footman_spec()
    doc = from_spec(spec)
    assert {e.equipment_id for e in spec.equipment} <= {p.id for p in doc.parts}
    weapon = next(e for e in spec.equipment if e.category == "weapon")
    item = {"equipment_id": weapon.equipment_id, "sha256": "a" * 64, "bone": "hand_l", "mode": "hand"}
    assert {row["status"] for row in inventory(spec, [item], [])} == {"unattached", "missing"}
    assert {row["status"] for row in inventory(spec, [item], [item])} == {"joined_unmeasured", "missing"}


def test_d0_and_children_share_one_spec(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from test_studio import DESCRIPTION, FakeQwen, footman_spec

    from text2model_forge.cli import _parser
    from text2model_forge.cli_make import _with_props_apart
    from text2model_forge.studio_models import new_studio_run
    from text2model_forge.studio_pipeline import StudioCoordinator
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path)
    calls = []

    class Once(FakeQwen):
        def compile_spec(self, brief):
            calls.append(brief)
            assert len(calls) == 1
            return footman_spec()

    coordinator = StudioCoordinator(store, qwen_factory=lambda _: Once())
    worker_calls = []

    def child(**kwargs):
        worker_calls.append(kwargs)
        file = tmp_path / (kwargs["run_id"] + ".glb")
        file.write_bytes(b"child")
        return SimpleNamespace(glb=file, exit_code=0)

    monkeypatch.setattr("text2model_forge.cli_make.make_asset", child)
    try:
        args = _parser().parse_args(
            [
                "make",
                DESCRIPTION,
                "--props",
                "auto",
                "--geometry",
                "trellis2.4b",
                "--prop-geometry",
                "instantmesh.large",
                "--run-id",
                "assembly",
            ]
        )
        settings = _with_props_apart(
            store, coordinator, DESCRIPTION, args, {"must_have_features": "A bright blue shield"}
        )
        assert len(worker_calls) == 2
        assert all(c["overrides"]["stage_parameters"]["D2"]["worker_id"] == "instantmesh.large" for c in worker_calls)
        assert all(c["overrides"]["delivery_mode"] == "static" for c in worker_calls)
        assert all(p["equipment_id"] and p["sha256"] for p in json.loads(settings["stage_parameters"]["D9"]["props"]))
        store.create("assembly", DESCRIPTION, settings)
        run = store.load("assembly")
        coordinator._run_d0(run)
        assert calls == [new_studio_run("assembly", DESCRIPTION, settings).compilation_brief()]
        assert run.stage("D0").metrics["equipment"] == "apart"
        assert len(coordinator._full_assembly_spec(run).equipment) >= 2
    finally:
        coordinator.close()
