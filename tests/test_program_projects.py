"""An editable preview survives a restart and stale clients cannot replace its parent."""

from pathlib import Path

import pytest

from text2model_forge.asset_language.projects import ProgramProject
from text2model_forge.asset_language.syntax import parse_patch, read
from text2model_forge.studio_store import StudioConflictError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "asset-language"


def test_persistent_chest_and_stale_client(tmp_path):
    program = read(EXAMPLES / "chest.forge")
    project = ProgramProject(tmp_path, "chest")
    initial = project.create(program, "blockout")
    patch = parse_patch((EXAMPLES / "red-lid.edit").read_text())
    child = project.edit(patch, 0)
    assert child["parent"] == initial["selected"]
    assert child["observations"]["clips"] == initial["observations"]["clips"]
    assert child["observations"]["parts"]["base"] == initial["observations"]["parts"]["base"]
    with pytest.raises(StudioConflictError):
        ProgramProject(tmp_path, "chest").edit(patch, 0)
    reopened = ProgramProject(tmp_path, "chest")
    assert reopened.show()["selected"] == child["selected"]
    assert reopened.select(initial["selected"], 1)["children"] == [child["selected"]]
    with pytest.raises(StudioConflictError):
        reopened.edit(patch, 0)
    assert reopened.select(child["selected"], 2)["glb_sha256"] == child["glb_sha256"]
    path = tmp_path / "saved.glb"
    assert reopened.export(path, 3)["glb_sha256"] == child["glb_sha256"]
    path = reopened.root / "revisions" / child["selected"] / "asset.glb"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        reopened.show()


def test_armour_edit_sequence_and_branch(tmp_path):
    folder = EXAMPLES / "armour"
    project = ProgramProject(tmp_path, "armour")
    initial = project.create(read(folder / "start.forge"), "armour")
    current = initial
    for n in range(1, 6):
        patch = parse_patch((folder / f"{n}.edit").read_text())
        current = project.edit(patch, n - 1)
        assert current["generation"] == n
    assert current["program"]["phases"][-1]["action"] == "jump"
    current = project.select(initial["selected"], 5)
    patch = parse_patch(f"from {read(folder / 'start.forge').revision}\npaint cape #A11111")
    branch = project.edit(patch, 6)
    assert branch["parent"] == initial["selected"]
    current = project.select(initial["selected"], 7)
    assert len(current["children"]) == 2
    assert current["glb_sha256"] == initial["glb_sha256"]


def test_bound_import_keeps_mesh_and_updates_binding(tmp_path):
    from text2model_forge.asset_language.blockout import preview
    from text2model_forge.asset_language.projects import digest
    from text2model_forge.asset_language.runtime import Interval

    program = read(EXAMPLES / "chest.forge")
    data, _ = preview(program)
    binding = Interval(kind="interval", revision=program.revision, source_sha256=digest(data),
                       phase="lift", clip="chest", start_s=0., end_s=1.)
    project = ProgramProject(tmp_path, "imported")
    parent = project.import_bound(program, data, binding)
    patch = parse_patch(f"from {program.revision}\nrate lift 0.5")
    child = project.edit(patch, 0)
    assert child["binding"]["end_s"] == 2.
    assert child["binding"]["source_sha256"] == child["glb_sha256"]
    assert child["parent"] == parent["selected"]
    assert project.select(parent["selected"], 1)["glb_sha256"] == digest(data)


def test_bound_speed_optimization_publishes_only_an_improvement(tmp_path):
    from text2model_forge.asset_language.biped import preview
    from text2model_forge.asset_language.projects import digest
    from text2model_forge.asset_language.runtime import Interval
    from text2model_forge.asset_language.timing import _read

    program = read(EXAMPLES / "armour" / "start.forge")
    data, _ = preview(program)
    clip = _read(data, program.asset)
    speed = clip.speed("body", 0, len(clip.grid)-1)
    assert speed > 0
    binding = Interval(kind="interval", revision=program.revision, source_sha256=digest(data),
                       phase=program.phases[0].id, clip=program.asset, joint="body",
                       start_s=0., end_s=float(clip.grid[-1]))
    project = ProgramProject(tmp_path, "imported")
    parent = project.import_bound(program, data, binding)
    unchanged = project.optimize_speed(speed, 0)
    assert unchanged["selected"] == parent["selected"] and unchanged["generation"] == 0
    child = project.optimize_speed(speed * .75, 0)
    assert child["generation"] == 1 and child["parent"] == parent["selected"]
    assert child["receipt"]["receipt"]["achieved_m_s"] == pytest.approx(speed * .75, abs=1e-5)


def test_automatic_bindings_support_atomic_edits_and_shift_following_phases(tmp_path):
    from text2model_forge.asset_language.blockout import preview

    program = read(EXAMPLES / "chest.forge")
    source, _ = preview(program)
    project = ProgramProject(tmp_path, "import-auto")
    initial = project.import_auto(program, source)
    assert not initial["receipt"]["discovery"]["unbound_phases"]
    assert {b["phase"] for b in initial["bindings"] if b["kind"] == "interval"} == {p.id for p in program.phases}
    patch = parse_patch(f"from {program.revision}\npaint lid #b43131\nrate lift 0.5")
    child = project.edit(patch, 0)
    intervals = {b["phase"]: b for b in child["bindings"] if b["kind"] == "interval"}
    assert intervals["lift"]["end_s"] == pytest.approx(2.)
    assert intervals[program.phases[1].id]["start_s"] == pytest.approx(2.)
    assert {b["source_sha256"] for b in child["bindings"]} == {child["glb_sha256"]}
    from text2model_forge.asset_language.program import Program

    updated = Program.model_validate(child["program"])
    _, actions = project.actions(child["selected"])
    assert len(actions["clips"]) == len(updated.phases)
    assert actions["clips"][0]["duration_seconds"] == pytest.approx(2.)
    assert project.show()["action_preview"]["clip"] == program.asset
    invalid = parse_patch(f'from {updated.revision}\npaint lid #d23456\nshape lid "new lid"')
    with pytest.raises(ValueError):
        project.edit(invalid, 1)
    assert project.show()["selected"] == child["selected"]


def test_visual_color_repair_only_publishes_measured_improvement(tmp_path):
    from text2model_forge.asset_language.blockout import preview
    from text2model_forge.asset_language.color_repair import repair

    program=read(EXAMPLES/"chest.forge")
    data,_=preview(program)
    project=ProgramProject(tmp_path,"color")
    first=project.import_auto(program,data)
    render=tmp_path/"render.png";render.write_bytes(b"fixture")
    rejected=repair(project,"lid","#cc3333",render,0,lambda *_:{"part":"base","matches":False,"proposed_color":"#cc3333","reason":"wrong scope"})
    assert rejected["selected"]==first["selected"]
    accepted=repair(project,"lid","#cc3333",render,0,lambda *_:{"part":"lid","matches":False,"proposed_color":"#cc3333","reason":"wrong color"})
    assert accepted["receipt"]["color_repair"]["accepted"]
    assert accepted["receipt"]["color_repair"]["after_error"]==0
    assert accepted["generation"]==1
