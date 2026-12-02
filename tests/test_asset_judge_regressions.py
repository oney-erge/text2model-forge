from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

from text2model_forge.asset_judge import Check, CheckResult, ChecklistJudge, build_checklist, verdict
from text2model_forge import judge_bench
from text2model_forge.judge_bench import _truth
from text2model_forge.mesh_measures import measure


def result(severity: str, value: str) -> CheckResult:
    check = Check(id="feature", kind="visual", severity=severity, description="required feature")
    return CheckResult(check=check, result=value, detail="", confidence=0.0)


def test_required_unknown_and_empty_results_are_uncertain() -> None:
    assert verdict([result("major", "unknown")]).verdict == "uncertain"
    assert verdict([]).verdict == "uncertain"
    assert verdict([result("minor", "unknown"), result("major", "pass")]).verdict == "pass"
    assert verdict([result("critical", "fail"), result("major", "unknown")]).verdict == "reject"


def test_missing_concept_is_not_substituted_with_a_model_render(tmp_path: Path) -> None:
    check = Check(id="parts", kind="visual", severity="major", description="parts",
                  question="Are the parts the same?", views=["concept", "front"])
    image = tmp_path / "front.png"
    image.touch()
    judge = ChecklistJudge(model="-", image_content=lambda path: {})
    review = judge.visual(check, {"front": image})
    assert review.result == "unknown"
    assert "missing views: concept" in review.detail


def test_material_and_explicit_color_are_separate() -> None:
    checks = build_checklist("A blue wooden stool with visible grain", materials=["wood"])
    ids = {check.id for check in checks}
    assert {"material", "palette", "texture"} <= ids
    checks = build_checklist("A wooden stool", materials=["wood"])
    assert "palette" not in {check.id for check in checks}


def test_expected_stool_shape_and_count_follow_the_brief() -> None:
    labels = {"legs": 4, "floating": False, "sheets": False, "strands": False, "hole": False,
              "seat": "square", "upright": True, "material_ok": True}
    checks = build_checklist("A four-legged stool with a square seat")
    truth = _truth(labels, checks)
    assert truth["supports"] is True
    assert truth["seat_shape"] is True


def test_benchmark_resumes_completed_cases_and_rejects_changed_input(tmp_path: Path, monkeypatch) -> None:
    fixture = tmp_path / "fixtures"
    fixture.mkdir()
    mesh = fixture / "asset.glb"
    mesh.write_bytes(b"mesh")
    (fixture / "cases.json").write_text(json.dumps({
        "case": {"mesh": "asset.glb", "brief": "A small stone", "labels": {"defective": False}}
    }), encoding="utf-8-sig")
    monkeypatch.setattr(judge_bench, "render_case", lambda *args: {})
    monkeypatch.setattr(judge_bench, "measure", lambda path: None)
    out = tmp_path / "results"
    kwargs = dict(case_folders=[fixture], out=out, strategies=["measured"], models=["-"],
                  blender_command=["blender"], progress=lambda line: None)
    first = judge_bench.run_bench(**kwargs)
    with (out / "results.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"case":')
    second = judge_bench.run_bench(**kwargs, resume=True)
    assert first == second
    assert len((out / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    mesh.write_bytes(b"changed")
    with pytest.raises(ValueError, match="inputs or configuration changed"):
        judge_bench.run_bench(**kwargs, resume=True)


def test_render_cache_invalidates_when_mesh_changes(tmp_path: Path, monkeypatch) -> None:
    mesh = tmp_path / "model.glb"
    mesh.write_bytes(b"original")
    calls = []

    def render(command, **kwargs):
        calls.append(command)
        request = json.loads(Path(command[command.index("--request") + 1]).read_text(encoding="utf-8"))
        output = Path(request["output_directory"])
        for view in judge_bench.VIEWS:
            (output / f"source_{view}.png").write_bytes(b"render")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(judge_bench.subprocess, "run", render)
    judge_bench.render_case("item", mesh, tmp_path, ["fake-blender"])
    judge_bench.render_case("item", mesh, tmp_path, ["fake-blender"])
    assert len(calls) == 1
    mesh.write_bytes(b"changed")
    judge_bench.render_case("item", mesh, tmp_path, ["fake-blender"])
    assert len(calls) == 2


def test_resume_detects_changed_model_digest(tmp_path: Path, monkeypatch) -> None:
    fixture = tmp_path / "fixtures"
    fixture.mkdir()
    (fixture / "asset.glb").write_bytes(b"mesh")
    (fixture / "cases.json").write_text(json.dumps({
        "case": {"mesh": "asset.glb", "brief": "A small stone", "labels": {"defective": False}}
    }), encoding="utf-8")
    monkeypatch.setattr(judge_bench, "render_case", lambda *args: {})
    monkeypatch.setattr(judge_bench, "measure", lambda path: None)
    model = {"name": "local", "digest": "old"}
    monkeypatch.setattr(judge_bench, "_http_json", lambda url: {"models": [model]})
    monkeypatch.setattr(judge_bench.ChecklistJudge, "judge", lambda *args: verdict([]))
    kwargs = dict(case_folders=[fixture], out=tmp_path / "results", strategies=["checklist"],
                  models=["local"], blender_command=["blender"], progress=lambda line: None)
    judge_bench.run_bench(**kwargs)
    assert json.loads((kwargs["out"] / "models.json").read_text(encoding="utf-8"))["local"]["digest"] == "old"
    model["digest"] = "new"
    with pytest.raises(ValueError, match="inputs or configuration changed"):
        judge_bench.run_bench(**kwargs, resume=True)


def test_holistic_benchmark_creates_a_valid_delivery_stage(tmp_path: Path, monkeypatch) -> None:
    from text2model_forge.studio_models import StudioAssetSpec

    spec = tmp_path / "spec.json"
    spec.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(StudioAssetSpec, "model_validate", lambda data: data)
    _, stage = judge_bench._spec_and_stage(spec)
    assert stage.stage_id == "D10"
    assert stage.gate_required
    assert stage.iteration == 1


def test_summary_separates_unknown_from_rejections() -> None:
    rows = [
        {"case": "clean", "strategy": "checklist", "model": "9b", "verdict": "uncertain",
         "defective": False, "source": "synthetic", "seconds": 1, "checks": {}, "issues": []},
        {"case": "broken", "strategy": "checklist", "model": "9b", "verdict": "uncertain",
         "defective": True, "source": "real", "seconds": 1, "checks": {}, "issues": []},
    ]
    summary = judge_bench.summarize(rows)
    config = summary["configurations"][0]
    assert config["clean_rejected"] == config["defects_rejected"] == 0
    assert config["clean_uncertain"] == config["defects_uncertain"] == 1
    assert summary["missed"] == []
    assert summary["by_source"]["checklist / 9b"]["real"]["uncertain"] == 1


def _strand_verdict(mesh: Path):
    checks = [check for check in build_checklist("A solid cube") if check.id == "strands"]
    return ChecklistJudge(model="-", image_content=lambda path: {}).judge(checks, measure(mesh), {})


def test_cube_corners_are_not_strands_at_all(tmp_path: Path) -> None:
    """The corners used to read as four "ambiguous" strands, which made every box-shaped prop uncertain."""
    mesh = tmp_path / "cube.glb"
    trimesh.creation.box().export(mesh)
    report = _strand_verdict(mesh)
    assert report.verdict == "pass"
    assert "ambiguous" not in report.results[0].detail


def test_a_hair_thin_thread_stays_uncertain(tmp_path: Path) -> None:
    """A thread a few cells across is too small to call either way: the check stays unknown, not a pass."""
    solid = np.zeros((200, 60, 200), bool)
    solid[:, :4, :] = True  # a base slab joins the block and the thread into one piece
    solid[10:90, :, 60:140] = True  # a block
    solid[160, :, 100] = True  # a half-percent-wide thread standing apart from it
    triangles = []
    for axis, sign in ((a, s) for a in range(3) for s in (-1, 1)):
        neighbour = np.roll(solid, -sign, axis=axis)
        edge = [slice(None)] * 3
        edge[axis] = -1 if sign == 1 else 0
        neighbour[tuple(edge)] = False
        u, v = [a for a in range(3) if a != axis]
        for index in np.argwhere(solid & ~neighbour):
            corners = []
            for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                point = index.astype(float)
                point[axis] += 1 if sign == 1 else 0
                point[u] += du
                point[v] += dv
                corners.append(point * 0.005)
            quad = corners if (sign == 1) == (axis != 1) else corners[::-1]
            triangles += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    triangles = np.array(triangles)
    mesh = trimesh.Trimesh(vertices=triangles.reshape(-1, 3), faces=np.arange(len(triangles) * 3).reshape(-1, 3))
    mesh.merge_vertices()
    mesh.export(tmp_path / "thread.glb")

    report = _strand_verdict(tmp_path / "thread.glb")
    assert report.verdict == "uncertain"
    assert "ambiguous" in report.results[0].detail


def test_matched_board_has_only_the_checklist_views(tmp_path: Path) -> None:
    views = {}
    for name in ("front", "quarter"):
        views[name] = tmp_path / f"{name}.png"
        Image.new("RGB", (32, 32), "white").save(views[name])
    board = judge_bench._board(views, tmp_path / "board.png", ("front", "quarter"))
    with Image.open(board) as image:
        assert image.size == (720, 480)
