"""make / export / report: from a brief to a verified bundle, headless."""
from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from test_autonomy_pipeline import blender_machine_config, build  # noqa: F401  (fixture re-used)
from test_studio import CHAIR_DESCRIPTION
from text2model_forge.export_bundle import NothingToExport, export_bundle, verify_bundle
from text2model_forge.make import EXIT_FAILED, EXIT_NEEDS_HUMAN, EXIT_OK, build_overrides, make_asset
from text2model_forge.run_report import build_run_report


def run_make(tmp_path: Path, executor, **kwargs):
    store, coordinator, worker = build(tmp_path, executor)
    stream = io.StringIO()
    result = make_asset(store=store, coordinator=coordinator, stream=stream, **kwargs)
    return store, coordinator, result, stream.getvalue()


def test_autopilot_goes_from_a_brief_to_a_verified_bundle(tmp_path: Path) -> None:
    out = tmp_path / "chair"
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, _, result, log = run_make(
            tmp_path / "ws", executor, description=CHAIR_DESCRIPTION,
            overrides=build_overrides(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use="Game-ready asset", must_have=None),
            out=out, interactive=False,
        )
    assert result.exit_code == EXIT_OK, result.message
    assert result.bundle == out and result.glb == out / "asset.glb"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "text2model-forge.bundle" and manifest["model"]["source_stage"] == "D10"
    assert manifest["model"]["quality"] == "delivered" and manifest["model"]["triangles"] and manifest["model"]["bytes"]
    assert manifest["approval"]["final_approved_by"] == "ai_judge"
    assert manifest["approval"]["release_eligible"] is False  # the AI approved it; a person has not
    assert manifest["generator"]["autonomy_level"] == 3
    # Portable: every path is relative and every file's hash is the manifest's.
    assert all(not Path(item["path"]).is_absolute() and ".." not in Path(item["path"]).parts for item in manifest["files"])
    assert {item["path"] for item in manifest["files"]} >= {"asset.glb", "report.html"}
    assert verify_bundle(out) == []
    (out / "asset.glb").write_bytes(b"tampered")
    assert verify_bundle(out) == ["asset.glb: hash does not match the manifest"]
    assert "needs" in result.message.lower() or "confirm" in result.message.lower()
    assert "Run asset-" in log


def test_a_glb_path_for_out_also_writes_the_bundle_beside_it(tmp_path: Path) -> None:
    out = tmp_path / "chair.glb"
    with ThreadPoolExecutor(max_workers=1) as executor:
        _, _, result, _ = run_make(
            tmp_path / "ws", executor, description=CHAIR_DESCRIPTION,
            overrides=build_overrides(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use=None, must_have=None),
            out=out, interactive=False,
        )
    assert result.exit_code == EXIT_OK
    assert out.is_file() and (tmp_path / "chair.bundle" / "manifest.json").is_file()
    assert result.glb == out


def test_without_a_terminal_a_human_gate_exits_with_the_way_to_continue_and_resumes(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, result, _ = run_make(
            tmp_path / "ws", executor, description=CHAIR_DESCRIPTION,
            overrides=build_overrides(profile="simple", autonomy=2, optimizer=None, animate=None, intended_use=None, must_have=None),
            interactive=False,
        )
        assert result.exit_code == EXIT_NEEDS_HUMAN
        assert result.stage == "D1" and f"--resume {result.run_id}" in result.message
        run = store.load(result.run_id)
        recommended = run.stage("D1").qwen_reviews[-1].recommended_evidence_id
        store.decide(result.run_id, "D1", "approve", "Fine.", recommended)
        second = make_asset(store=store, coordinator=coordinator, run_id=result.run_id, resume=True, stream=io.StringIO(), interactive=False)
        assert second.exit_code == EXIT_NEEDS_HUMAN and second.stage == "D10"  # D8 was the judge's to decide
        store.decide(result.run_id, "D10", "approve", "Ship.", None)
        finished = make_asset(store=store, coordinator=coordinator, run_id=result.run_id, resume=True, stream=io.StringIO(), interactive=False)
    assert finished.exit_code == EXIT_OK


def test_at_a_terminal_the_gate_is_put_to_the_user(tmp_path: Path) -> None:
    answers = iter(["x", "a", "a"])  # an unknown answer is re-asked, then approve D1 and D10
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    with ThreadPoolExecutor(max_workers=1) as executor:
        _, _, result, log = run_make(
            tmp_path / "ws", executor, description=CHAIR_DESCRIPTION,
            overrides=build_overrides(profile="simple", autonomy=2, optimizer=None, animate=None, intended_use=None, must_have=None),
            ask=ask, interactive=True,
        )
    assert result.exit_code == EXIT_OK
    assert len(prompts) == 3 and "[a]pprove" in prompts[0]
    assert "D1 Concept is waiting for you" in log and "<- recommended" in log
    assert "Please answer" in log


def test_a_rejection_from_the_terminal_needs_a_comment(tmp_path: Path) -> None:
    answers = iter(["r", "", "q"])  # reject with no comment is refused, then leave it for Studio
    with ThreadPoolExecutor(max_workers=1) as executor:
        _, _, result, log = run_make(
            tmp_path / "ws", executor, description=CHAIR_DESCRIPTION,
            overrides=build_overrides(profile="simple", autonomy=2, optimizer=None, animate=None, intended_use=None, must_have=None),
            ask=lambda prompt: next(answers), interactive=True,
        )
    assert result.exit_code == EXIT_NEEDS_HUMAN
    assert "needs a comment" in log


def test_a_short_brief_is_refused_before_anything_is_created(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor)
        with pytest.raises(ValueError, match="at least 20"):
            make_asset(store=store, coordinator=coordinator, description="a chair", stream=io.StringIO())
    assert store.list() == []


def test_overrides_carry_autonomy_animation_clips_and_the_optimizer_switch() -> None:
    overrides = build_overrides(
        profile="simple", autonomy=3, optimizer=False, animate=["idle", "walk"], intended_use="Game-ready asset", must_have="two rope handles"
    )
    assert overrides["autonomy"]["level"] == 3 and overrides["optimizer"]["enabled"] is False
    assert overrides["must_have_features"] == "two rope handles Animation clips required: idle, walk."
    assert overrides["intended_use"] == "Game-ready asset" and overrides["profile"] == "simple"
    plain = build_overrides(profile="simple", autonomy=None, optimizer=None, animate=None, intended_use=None, must_have=None)
    assert plain["autonomy"]["level"] == 2 and plain["optimizer"]["enabled"] is True and plain["must_have_features"] is None


def test_exporting_a_run_with_no_geometry_is_refused_clearly(tmp_path: Path) -> None:
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path)
    store.create("empty", CHAIR_DESCRIPTION)
    with pytest.raises(NothingToExport, match="has not produced a GLB"):
        export_bundle(store, "empty", tmp_path / "out")


def test_bundle_keeps_the_selected_surface_worker_provenance(tmp_path: Path) -> None:
    import json
    from text2model_forge.studio_models import StudioHumanDecision
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path / "ws")
    run = store.create("provenance", CHAIR_DESCRIPTION)
    root = store.run_root(run.run_id)
    glb = root / "asset.glb"
    glb.write_bytes(b"candidate")
    store.evidence(run, "D9", glb, evidence_id="d9-i01-candidate-glb", label="GLB",
                   media_type="model/gltf-binary", metrics={"role": "candidate_runtime_glb"})
    for iteration in (1, 2):
        receipt = root / f"receipt-{iteration}.json"
        receipt.write_text(json.dumps({"backend": "trellis2_existing_mesh", "model_revision": f"revision-{iteration}",
                                       "license_sources": {"encoder": "https://example.org/encoder"}}), encoding="utf-8")
        store.evidence(run, "D8", receipt, evidence_id=f"d8-i{iteration:02d}-texture-worker", label="provenance",
                       media_type="application/json", metrics={"role": "texture_worker_receipt"})
    run.stage("D8").human_decisions.append(StudioHumanDecision(decision_id="d", decision="approve",
                                                               selected_evidence_id="d8-i01-surface-board"))
    store.save(run)
    bundle = tmp_path / "bundle"
    manifest = export_bundle(store, run.run_id, bundle)
    provenance = manifest["generator"]["surface_provenance"]
    assert provenance["selected_iteration"] == 1
    assert json.loads((bundle / provenance["file"]).read_text(encoding="utf-8"))["model_revision"] == "revision-1"
    assert any(item["path"] == provenance["file"] for item in manifest["files"])


def test_export_refuses_to_overwrite_a_folder_that_is_not_a_bundle(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, _, result, _ = run_make(
            tmp_path / "ws", executor, description=CHAIR_DESCRIPTION,
            overrides=build_overrides(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use=None, must_have=None),
            interactive=False,
        )
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        export_bundle(store, result.run_id, precious)
    assert (precious / "notes.txt").read_text(encoding="utf-8") == "keep me"
    export_bundle(store, result.run_id, tmp_path / "again")
    export_bundle(store, result.run_id, tmp_path / "again")  # a previous bundle is replaced


def test_the_run_report_names_who_decided_and_escapes_everything(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, _, result, _ = run_make(
            tmp_path / "ws", executor, description=CHAIR_DESCRIPTION,
            overrides=build_overrides(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use="Game-ready asset", must_have=None),
            interactive=False,
        )
    run = store.load(result.run_id)
    run.title = "<script>alert(1)</script> chair"
    report = build_run_report(run, lambda relative: f"/artifact/{relative}")
    assert "<script>alert(1)</script>" not in report and "&lt;script&gt;" in report
    assert "AI judge" in report and "autonomy 3" in report and "Autopilot" in report
    assert "awaiting human confirmation" in report
    assert "D2 · 3D generation" in report and "Output budget" in report


def test_a_run_that_fails_late_still_leaves_its_best_geometry_and_report(tmp_path: Path) -> None:
    """Sixth live run: D0 to D3 ran unattended, then the surface bake failed. The user must not be left with nothing."""
    from test_autonomy_pipeline import FakeComfy, StudioCoordinator, ChairQwen, FakeWorkerExecutor
    from test_studio import FakeScriptRunner
    from text2model_forge.studio_store import StudioStore

    class SurfaceBakeFails(FakeScriptRunner):
        def _script_bake_surface(self, command):
            raise RuntimeError("painted vertex projection failed: too_many_uncovered_vertices")

    store = StudioStore(tmp_path / "ws")
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: ChairQwen(), comfy_factory=lambda run: FakeComfy(),
            worker_executor=FakeWorkerExecutor(), script_runner=SurfaceBakeFails(), executor=executor,
        )
        out = tmp_path / "partial.glb"
        result = make_asset(
            store=store, coordinator=coordinator, description=CHAIR_DESCRIPTION, stream=io.StringIO(), interactive=False, out=out,
            overrides=build_overrides(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use=None, must_have=None),
        )
    assert result.exit_code == EXIT_FAILED and result.stage == "D8"
    assert "too_many_uncovered_vertices" in result.message and "geometry only, not a delivered asset" in result.message
    assert f"--resume {result.run_id}" in result.message
    manifest = json.loads((tmp_path / "partial.bundle" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"]["quality"] == "geometry_only" and manifest["approval"]["final_approved"] is False
    assert out.is_file() and (tmp_path / "partial.bundle" / "report.html").is_file()
    assert verify_bundle(tmp_path / "partial.bundle") == []


def test_make_starts_from_a_picture(tmp_path: Path) -> None:
    """make --image wrote the picture into the run folder before creating the run, so create() refused it every time."""
    picture = tmp_path / "chair.png"
    image = Image.new("RGB", (160, 220), (200, 205, 215))
    ImageDraw.Draw(image).rectangle([40, 30, 120, 190], fill=(110, 70, 35))
    image.save(picture)
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, _, result, _ = run_make(
            tmp_path / "ws", executor, description=CHAIR_DESCRIPTION, image=picture,
            overrides=build_overrides(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use=None, must_have=None),
            interactive=False,
        )
    assert result.exit_code == EXIT_OK, result.message
    run = store.load(result.run_id)
    assert (store.run_root(result.run_id) / run.source_image).read_bytes() == picture.read_bytes()


def test_an_exported_report_carries_no_local_paths(tmp_path: Path) -> None:
    """The clean-machine bundle's report quoted a worker error ending in "logs: /home/newuser/"."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, _, result, _ = run_make(
            tmp_path / "ws", executor, description=CHAIR_DESCRIPTION,
            overrides=build_overrides(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use=None, must_have=None),
            interactive=False,
        )
    run = store.load(result.run_id)
    windows = "C:" + chr(92) + "Users" + chr(92) + "Ada" + chr(92) + "secret.log"
    run.stage("D3").error = f"failed; logs: {store.workspace}/studio/x.log then {windows} and /home/newus see http://127.0.0.1:8188/prompt"
    store.save(run)
    export_bundle(store, result.run_id, tmp_path / "bundle")
    text = (tmp_path / "bundle" / "report.html").read_text(encoding="utf-8")
    assert str(store.workspace) not in text and "Ada" not in text and "/home/newus" not in text
    assert "[workspace]/studio/x.log" in text and "http://127.0.0.1:8188/prompt" in text



def test_make_can_name_this_runs_geometry_backend_without_touching_other_stage_settings() -> None:
    base = dict(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use=None, must_have=None)
    assert "D2" not in (build_overrides(**base).get("stage_parameters") or {})
    chosen = build_overrides(**base, geometry="trellis2.4b", extra={"stage_parameters": {"D2": {"seed": 5}, "D8": {"denoise": 0.5}}})
    assert chosen["stage_parameters"] == {"D2": {"seed": 5, "backend": "trellis2.4b", "worker_id": "trellis2.4b"}, "D8": {"denoise": 0.5}, "D9": {"sprites": "off"}}
    from text2model_forge.cli_make import GEOMETRY_BACKENDS
    from text2model_forge.stage_optimizer import _ALL_BACKENDS

    assert GEOMETRY_BACKENDS == _ALL_BACKENDS


def test_make_can_ask_for_a_learned_rigger_for_this_run() -> None:
    base = dict(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use=None, must_have=None)
    assert "D4" not in (build_overrides(**base).get("stage_parameters") or {})
    both = build_overrides(**base, geometry="trellis2.4b", rig="skintokens")
    assert both["stage_parameters"] == {"D2": {"backend": "trellis2.4b", "worker_id": "trellis2.4b"}, "D4": {"landmarks": "skintokens"}, "D9": {"sprites": "off"}}


def test_make_can_name_a_trained_motion_model_for_this_run() -> None:
    base = dict(profile="simple", autonomy=3, optimizer=None, animate=None, intended_use=None, must_have=None)
    got = build_overrides(**base, motion_model="C:/runs/t2", rig="skintokens")
    assert got["stage_parameters"] == {"D4": {"landmarks": "skintokens"}, "D7": {"motion_model_run": "C:/runs/t2"}, "D9": {"sprites": "off"}}
    assert "D7" not in (build_overrides(**base).get("stage_parameters") or {})


def test_props_apart_makes_each_carried_item_on_its_own_and_lists_its_bone(tmp_path) -> None:
    """``make --props apart``: the footman's sword and shield are each made as a static asset before he is, and his run
    gets the list with the bone each rides (Forge's hand_l is the character's right hand)."""
    from types import SimpleNamespace

    from text2model_forge.make import PROP_ALONE, make_props_apart, prop_brief

    equipment = [SimpleNamespace(equipment_id="arming_sword", category="weapon", side="right", description="An arming sword held in the right hand."),
                 SimpleNamespace(equipment_id="broad_shield", category="shield", side="left", description="A broad shield strapped to the left forearm."),
                 SimpleNamespace(equipment_id="steel_helm", category="armor", side="center", description="A steel helm.")]
    asked = []

    def make_prop(prop_id, brief):
        asked.append((prop_id, brief))
        path = tmp_path / f"{prop_id}.glb"
        path.write_bytes(b"glb")
        return path

    made = make_props_apart(lambda brief: SimpleNamespace(equipment=equipment), make_prop, "A footman ...", "run-7")
    assert asked == [("run-7-prop-arming-sword", f"An arming sword, {PROP_ALONE}"), ("run-7-prop-broad-shield", f"A broad shield, {PROP_ALONE}")]
    assert [(item["bone"], item["mode"]) for item in made] == [("hand_l", "hand"), ("elbow_r", "forearm")]
    assert made[0]["description"] == "An arming sword held in the right hand."
    assert prop_brief("A longsword gripped in his left hand") == f"A longsword, {PROP_ALONE}"
    failed = make_props_apart(lambda brief: SimpleNamespace(equipment=equipment), lambda prop_id, brief: None, "A footman ...", "run-8")
    assert failed == []                                                 # a prop that was not made is left out, not faked


def test_a_prop_made_apart_is_bundled_beside_the_characters_bundle_never_inside_it(tmp_path) -> None:
    """The first knight made with props apart ran to the end and then lost his bundle: his sword and shield had been
    bundled inside his own bundle folder, and the bundle writer refuses a folder that already holds files (19 December)."""
    from text2model_forge.make import prop_folder

    out = tmp_path / "bundles" / "knight"
    folder = prop_folder(out, tmp_path / "workspace", "knight-prop-longsword")
    folder.mkdir(parents=True)
    (folder / "asset.glb").write_bytes(b"glb")
    assert out not in folder.parents and folder.parent == tmp_path / "bundles" / "knight-props"
    assert not out.exists() or not any(out.iterdir())                  # what export_bundle requires of its folder
    assert prop_folder(None, tmp_path / "workspace", "p") == tmp_path / "workspace" / "props" / "p"
    source = (Path(__file__).resolve().parents[1] / "src/text2model_forge/cli_make.py").read_text(encoding="utf-8")
    assert "target = prop_folder(args.out, store.workspace, prop_id)" in source


def test_a_prop_is_asked_for_in_a_hard_material_of_its_owner_and_never_of_cloth() -> None:
    """"A round shield" alone was drawn green on the green backdrop (19 December)."""
    from text2model_forge.make import PROP_ALONE, prop_brief

    assert prop_brief("A round shield strapped to the left arm", ["metal", "leather"]) == f"A round shield of metal, {PROP_ALONE}"
    assert prop_brief("A wooden bow held in the left hand", ["cloth", "metal"]) == f"A wooden bow, {PROP_ALONE}"
    assert prop_brief("A bow held in the left hand", ["cloth", "leather"]) == f"A bow, {PROP_ALONE}"
    assert prop_brief("An iron mace", ["steel"]) == f"An iron mace, {PROP_ALONE}"


def test_props_use_the_machines_default_generator_whatever_the_character_uses(monkeypatch) -> None:
    from types import SimpleNamespace
    from text2model_forge import settings
    from text2model_forge.cli_make import _prop_backend

    args = SimpleNamespace(profile="advanced", prop_geometry=None, geometry="trellis2.4b")
    config = {"stages.D2.prop_backend": ""}
    monkeypatch.setattr(settings, "resolve_settings", lambda profile: config)
    assert _prop_backend(args) is None
    config["stages.D2.prop_backend"] = "instantmesh.large"
    assert _prop_backend(args) == "instantmesh.large"
    args.prop_geometry = "hunyuan3d"
    assert _prop_backend(args) == "hunyuan3d"
