"""A character is delivered with the 3D generator's own textured mesh when it made one; the chain's rig carries it."""
from __future__ import annotations

import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from test_studio import (DESCRIPTION, FakeComfy, FakeQwen, FakeScriptRunner, FakeWorkerExecutor, _approve_gate,
                         _machine_config_with_blender, _synthetic_image, _synthetic_mesh, _wait_for_stage_settled)
from text2model_forge.export_bundle import export_bundle, verify_bundle
from text2model_forge.studio_pipeline import StudioCoordinator, glb_has_texture
from text2model_forge.studio_store import StudioStore

ROOT = Path(__file__).resolve().parents[1]


def _glb(path: Path, document: dict) -> Path:
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(body)) + struct.pack("<I4s", len(body), b"JSON") + body)
    return path


def test_a_texture_is_a_base_colour_image_not_just_any_file(tmp_path) -> None:
    textured = {"images": [{"mimeType": "image/png"}], "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]}
    assert glb_has_texture(_glb(tmp_path / "a.glb", textured))
    assert not glb_has_texture(_glb(tmp_path / "b.glb", {"materials": [{"pbrMetallicRoughness": {}}]}))
    assert not glb_has_texture(_glb(tmp_path / "c.glb", {"images": [{}], "materials": [{"normalTexture": {"index": 0}}]}))
    (tmp_path / "d.glb").write_bytes(b"not a glb")
    assert not glb_has_texture(tmp_path / "d.glb") and not glb_has_texture(tmp_path / "missing.glb")


def _deliver(tmp_path, monkeypatch, *, has_texture: bool, skin_writes: bool, settings: dict | None = None,
             qwen=FakeQwen, overrides: dict | None = None, expect: str = "approved", workers=FakeWorkerExecutor):
    monkeypatch.setattr("text2model_forge.studio_pipeline.load_local_config", lambda *a, **k: _machine_config_with_blender(tmp_path))
    monkeypatch.setattr("text2model_forge.studio_pipeline.glb_has_texture", lambda path: has_texture)
    monkeypatch.setattr("text2model_forge.studio_pipeline.glb_summary", lambda path: {
        "skins": 1, "joints": 21, "animations": ["idle"], "colours": False, "triangles": 280000,
        "textured": Path(path).read_bytes() == b"generator body"})
    from test_studio import measured_footman
    monkeypatch.setattr("text2model_forge.studio_pipeline.measure_delivered", lambda path, **_: measured_footman("idle"))

    class Skinning(FakeScriptRunner):
        skinned: list = []

        def _script_run_motion_candidate_pipeline(self, command):
            super()._script_run_motion_candidate_pipeline(command)
            master = Path(self._argument(command, "--output-root")) / "surface" / "text2model_surface_master.blend"
            master.parent.mkdir(parents=True, exist_ok=True)
            master.write_bytes(b"painted master")

        def _script_export_runtime_glb(self, command):
            output = Path(self._argument(command, "--output"))
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"repainted body")

        def _script_skin_generator_mesh(self, command):
            Skinning.skinned.append(command)
            if skin_writes:
                Path(self._argument(command, "--output")).write_bytes(b"generator body")

        def _script_render_character_actions(self, command):
            frames = Path(self._argument(command, "--output-directory"))
            frames.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (90, 120, 90)).save(frames / "idle_00.png")
            views = self._character_views(command)
            (frames / "index.json").write_text(
                json.dumps({"actions": {"idle": ["idle_00.png"]}, "size": 32, "views": views}), encoding="utf-8")

    Skinning.skinned = []
    store = StudioStore(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(store, qwen_factory=lambda run: qwen(), comfy_factory=lambda run: FakeComfy(),
                                        worker_executor=workers(), script_runner=Skinning(), executor=executor)
        stage_parameters = {"D9": {"sprites": "off", **(settings or {})}, **(overrides or {})}
        store.create("skin-v1", DESCRIPTION, {"stage_parameters": stage_parameters})
        coordinator.submit("skin-v1")
        for gate in ("D1", "D4", "D7", "D8"):
            _approve_gate(store, coordinator, "skin-v1", gate)
        run = _wait_for_stage_settled(store, "skin-v1", "D9" if expect == "failed" else "D10")
    events = [json.loads(line)["event_type"] for line in (store.run_root("skin-v1") / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    folder = store.run_root("skin-v1") / "D9_delivery" / "iteration-01"
    return run, events, folder, Skinning.skinned


def test_the_generators_textured_mesh_is_delivered_on_the_chains_rig(tmp_path, monkeypatch) -> None:
    """The repaint dropped the generator's texture and drew the character again from words: a knight with a blue shield
    came out as blotches (19 December). The delivered file is the generator's mesh moved by the copy's skeleton."""
    run, events, folder, skinned = _deliver(tmp_path, monkeypatch, has_texture=True, skin_writes=True)
    assert "generator_surface_used" in events and run.stage("D9").state == "approved"
    assert (folder / "character.glb").read_bytes() == b"generator body"
    assert (folder / "character_painted.glb").read_bytes() == b"repainted body"      # the repaint stays beside it
    command = skinned[-1]
    assert command[command.index("--rigged") + 1].endswith("character_painted.glb")
    glb = next(item for item in run.stage("D9").evidence if item.metrics.get("role") == "candidate_runtime_glb")
    assert glb.metrics["painted"] is True
    source = next(item for item in run.stage("D2").evidence if item.media_type == "model/gltf-binary")
    assert glb.metrics["surface_source_evidence_id"] == source.evidence_id
    assert glb.metrics["surface_source_sha256"] == source.sha256


@pytest.mark.parametrize("has_texture, settings", [
    (False, None),                       # InstantMesh: no texture of its own
    (True, {"surface": "painted"}),      # told to deliver the repaint
])
def test_the_repaint_is_made_and_kept_when_the_generators_mesh_is_not_used(tmp_path, monkeypatch, has_texture, settings) -> None:
    run, events, folder, skinned = _deliver(tmp_path, monkeypatch, has_texture=has_texture, skin_writes=True, settings=settings)
    assert run.stage("D9").state == "approved" and "generator_surface_used" not in events and not skinned
    assert (folder / "character.glb").read_bytes() == b"repainted body"
    assert run.stage("D8").metrics.get("method") != "generator_surface_v1"


def test_when_nothing_was_repainted_a_mesh_that_will_not_skin_stops_delivery(tmp_path, monkeypatch) -> None:
    """D8 keeps the generator's surface and repaints nothing; a swap that fails must not ship the grey carrier."""
    run, events, folder, skinned = _deliver(tmp_path, monkeypatch, has_texture=True, skin_writes=False, expect="failed")
    assert skinned and "generator_surface_not_used" in events and run.stage("D9").state == "failed"
    assert "no repaint was made" in (run.stage("D9").error or "")


def test_nothing_is_repainted_when_the_generators_surface_will_ship(tmp_path, monkeypatch) -> None:
    """The repaint was never delivered, and a wizard stopped on it: 8.3% of its carrier's points unseen (19 December)."""
    run, _, _, _ = _deliver(tmp_path, monkeypatch, has_texture=True, skin_writes=True)
    d8 = run.stage("D8")
    assert d8.metrics["method"] == "generator_surface_v1" and d8.state == "approved"
    roles = {item.metrics.get("role") for item in d8.evidence}
    assert {"surface_master", "surface_validation"} <= roles
    surface = StudioStore(tmp_path).run_root("skin-v1") / "D7_D10_chain" / "surface"
    assert (surface / "text2model_surface_master.blend").read_bytes() == b"synthetic-retargeted"
    assert not (surface / "surface_review.png").exists()                                     # no bake ran


def test_the_blender_scripts_keep_the_generators_surface() -> None:
    skin = (ROOT / "resources/adapters/skin_generator_mesh.py").read_text(encoding="utf-8")
    assert "if mean > MAX_MEAN or p99 > MAX_P99:" in skin and "return NOT_THE_SAME_SHAPE" in skin
    attach = (ROOT / "resources/adapters/attach_props.py").read_text(encoding="utf-8")
    assert 'material.name = f"forge_equipment_{index}"' in attach and "_vertex_colour_material(" in attach
    render = (ROOT / "resources/adapters/render_character_actions.py").read_text(encoding="utf-8")
    assert "if any(textured(material) for material in mesh.data.materials):" in render
    # A texture is lit from all round on the same dark backdrop: under two suns alone a silver breastplate rendered near
    # black in the pictures the judge reads colours from (19 December; compared on a delivered knight).
    assert "if generator:" in render and 'path.outputs["Is Camera Ray"]' in render
    assert "sun.data.energy = 1.5 if generator else 3.0" in render


def test_the_final_review_judges_the_delivered_file_with_the_whole_specification(tmp_path, monkeypatch) -> None:
    """The final review judged the paint stage's pictures of the body: a knight with a sword and shield joined at delivery
    failed "has a sword" and was sent back to be redrawn with them (19 December)."""
    seen: list = []

    class Watching(FakeQwen):
        def review_delivery(self, spec, stage, selected_concept, delivery_board, metrics):
            seen.append((spec, dict(metrics)))
            return super().review_delivery(spec, stage, selected_concept, delivery_board, metrics)

    joined = [
        {"equipment_id": "sword", "bone": "hand_l", "mode": "hand", "sha256": "a" * 64},
        {"equipment_id": "shield", "bone": "elbow_r", "mode": "forearm", "sha256": "b" * 64},
    ]
    monkeypatch.setattr(StudioCoordinator, "_attach_props", lambda self, run, output: (output, {
        "skins": 1, "joints": 21, "animations": ["idle"], "colours": False, "textured": True,
        "triangles": 280000, "equipment_joined": joined,
    }))
    run, _, folder, _ = _deliver(tmp_path, monkeypatch, has_texture=True, skin_writes=True, qwen=Watching,
                                 settings={"props": json.dumps(joined)}, overrides={"D1": {"equipment": "apart"}})
    roles = {item.metrics.get("role"): item for item in run.stage("D9").evidence}
    assert {"judge_view_front", "judge_view_quarter", "judge_view_right", "judge_view_back"} <= set(roles)
    from text2model_forge.studio_store import StudioStore as Store

    views = StudioCoordinator(Store(tmp_path), qwen_factory=lambda run: FakeQwen(), comfy_factory=lambda run: FakeComfy(),
                              worker_executor=FakeWorkerExecutor(), script_runner=FakeScriptRunner())._delivery_views(run)
    assert views["front"].parent == folder / "views"                                        # not the paint stage's views
    spec, metrics = seen[-1]
    assert {item.category for item in spec.equipment} >= {"weapon", "shield"}          # D0's file, not the body's
    assert "shows the body only" in metrics["note"]
    assert not run.spec.equipment
    assert roles["judge_view_front"].metrics.get("source_glb_sha256") == roles["candidate_runtime_glb"].sha256


def test_missing_separate_equipment_cannot_deliver_the_unarmed_fallback(tmp_path, monkeypatch):
    run, _, folder, _ = _deliver(tmp_path, monkeypatch, has_texture=True, skin_writes=True,
                                 overrides={"D1": {"equipment": "apart"}}, expect="failed")
    assert "sword" in run.stage("D9").error and "shield" in run.stage("D9").error
    assert not (folder / "actions").exists() and run.stage("D10").state == "pending"
    assert {row["status"] for row in json.loads((folder / "equipment.json").read_text())["equipment"]} == {"missing"}


def test_a_failed_prop_or_a_shipped_generator_surface_never_routes_back(tmp_path, monkeypatch) -> None:
    from text2model_forge.requirements import Requirement
    from text2model_forge.studio_autonomy import AutonomyMixin

    run, _, _, _ = _deliver(tmp_path, monkeypatch, has_texture=True, skin_writes=True)
    store = StudioStore(tmp_path)
    run = store.load("skin-v1")
    run.autonomy = run.autonomy.model_copy(update={"level": 3, "human_stages": []})    # the AI owns every gate
    stage = run.stage("D10")
    sword = Requirement(id="req_part_sword", kind="part", text="has a sword", subject="sword", made_apart=True)
    cloak = Requirement(id="req_color_cloak", kind="color", text="the cloak is blue", subject="cloak", value="blue")
    run.requirements = [sword, cloak]
    assert not StudioCoordinator(store)._final_route_options(run, ["material"], ["route.surface"])
    coordinator = AutonomyMixin.__new__(AutonomyMixin)
    coordinator.store = store

    def route(check: str, target: str):
        monkeypatch.setattr(AutonomyMixin, "_requested_route", staticmethod(
            lambda stage: {"overrides": {"route_to": target, "route_check": check}, "route": True}))
        return AutonomyMixin._route_upstream(coordinator, run, stage)

    assert route("req_part_sword", "D1") is False            # a prop is not in the body's stages
    assert route("req_color_cloak", "D8") is False           # the generator's surface ships: a repaint changes nothing
    assert not any(item.decision == "rollback" for item in run.stage("D10").human_decisions)
    assert route("req_color_cloak", "D1") is True            # the control: an ordinary failure does go back


@pytest.fixture
def assembled(tmp_path, monkeypatch):
    """The delivery runner draws the GLB. An earlier paint of the body is deliberately available too."""
    from text2model_forge.requirements import Requirement, RequirementResult

    seen = []

    class Watching(FakeQwen):
        def review_delivery(self, spec, *args):
            seen.append({item.category for item in spec.equipment})
            return super().review_delivery(spec, *args)

        def judge_requirements(self, items, pictures, context):
            seen.extend((item.id, pictures) for item in items)
            return [RequirementResult(requirement_id=item.id, stage_id=context.stage_id, result="pass") for item in items]

    class Rendering(FakeScriptRunner):
        def _script_render_character_actions(self, command):
            frames = Path(self._argument(command, "--output-directory"))
            _synthetic_image(frames / "idle.png")
            (frames / "index.json").write_text(json.dumps({
                "actions": {"idle": ["idle.png"]}, "size": 64, "views": self._character_views(command),
            }), encoding="utf-8")

    from test_studio import measured_footman
    monkeypatch.setattr("text2model_forge.studio_pipeline.measure_delivered", lambda path, **kwargs: measured_footman("idle"))
    store = StudioStore(tmp_path)
    run = store.create("assembled-v1", DESCRIPTION, {"stage_parameters": {
        "D1": {"equipment": "apart"}, "D9": {"sprites": "off"}}})
    coordinator = StudioCoordinator(store, qwen_factory=lambda run: Watching(), comfy_factory=lambda run: FakeComfy(),
                                    worker_executor=FakeWorkerExecutor(), script_runner=Rendering())
    monkeypatch.setattr(coordinator, "_configured_blender", lambda: Path("blender"))
    monkeypatch.setattr(coordinator, "_painted_views", lambda run: {"front": _synthetic_image(tmp_path / "body.png")})
    coordinator._run_d0(run)
    run.requirements = [
        Requirement(id="req_part_sword", kind="part", text="a sword", subject="sword", made_apart=True),
        Requirement(id="req_material_shield", kind="material", text="steel shield", subject="shield", value="steel",
                    made_apart=True),
    ]
    stage = run.stage("D9")
    stage.iteration = 1
    folder = store.run_root(run.run_id) / "D9_delivery" / "iteration-01"
    candidate = _synthetic_mesh(folder / "character.glb")
    record = store.evidence(run, "D9", candidate, evidence_id="d9-i01-character-glb", label="Joined character",
                            media_type="model/gltf-binary", metrics={"role": "candidate_runtime_glb", "iteration": 1})
    coordinator._deliver_character(run, stage, candidate)
    return coordinator, run, folder, record.sha256, seen


def test_d10_uses_joined_views_for_material_and_shape_and_records_the_asset(assembled):
    coordinator, run, folder, digest, seen = assembled
    # Another D0 JSON (e.g. a report) must not replace the approved spec.
    extra = folder / "additional.json"
    extra.write_text(run.spec.model_dump_json(), encoding="utf-8")
    coordinator.store.evidence(run, "D0", extra, evidence_id="additional", label="Other", media_type="application/json")
    coordinator._run_d10(run)
    assert seen[0] == {"weapon", "shield"} and not run.spec.equipment
    assert {key for key, _ in seen[1:]} == {"req_part_sword", "req_material_shield"}
    for _, pictures in seen[1:]:
        assert pictures == {key: folder / "views" / f"{angle}.png"
                            for key, angle in (("front", "front"), ("quarter", "quarter"), ("back", "back"), ("side", "right"))}
    assert {item.artifact for item in run.stage("D10").requirement_results} == {digest}


@pytest.mark.parametrize("change", ["view", "missing", "source", "board", "spec", "measurement"])
def test_d10_rejects_unbound_assembly_evidence_before_review(assembled, change):
    coordinator, run, folder, _, seen = assembled
    view = next(e for e in run.stage("D9").evidence if e.metrics.get("role") == "judge_view_back")
    if change == "measurement":
        (folder / "delivery_measurement.json").write_text("{}")
    elif change == "spec":
        spec = coordinator.store.run_root(run.run_id) / "D0_brief" / "asset_spec.json"
        spec.write_text(run.spec.model_dump_json(), encoding="utf-8")
    elif change == "source":
        view.metrics["source_glb_sha256"] = "0" * 64
    elif change == "missing":
        run.stage("D9").evidence.remove(view)
    elif change == "board":
        _synthetic_image(folder / "action_board.png")
    else:
        _synthetic_image(folder / "views" / "back.png")
    with pytest.raises(RuntimeError, match="D0" if change == "spec" else "D9"):
        coordinator._run_d10(run)
    assert not seen


@pytest.fixture
def surfaced(assembled):
    coordinator, run, folder, _, _ = assembled
    store = coordinator.store
    root = store.run_root(run.run_id)
    source = store.evidence(
        run, "D2", _synthetic_mesh(root / "first" / "model.glb"), evidence_id="d2-i01-glb",
        label="Selected source", media_type="model/gltf-binary",
        metrics={"backend": "trellis2.4b", "texture_size": 4096, "source_revision": "abc123",
                 "weights": "C:/private/machine/model-weights", "local_note": "private metadata"})
    store.evidence(run, "D2", _synthetic_mesh(root / "second" / "model.glb"), evidence_id="d2-i02-glb",
                   label="Discarded retry", media_type="model/gltf-binary", metrics={"texture_size": 1024})
    receipt = root / "texture_worker.json"
    receipt.write_text(json.dumps({"backend": "repaint_worker"}), encoding="utf-8")
    store.evidence(run, "D8", receipt, evidence_id="d8-i01-texture-worker", label="Repaint receipt",
                   media_type="application/json", metrics={"role": "texture_worker_receipt"})
    candidate = next(item for item in run.stage("D9").evidence if item.metrics["role"] == "candidate_runtime_glb")
    candidate.metrics.update({"surface": "generator", "surface_source_evidence_id": source.evidence_id,
                              "surface_source_sha256": source.sha256})
    store.save(run)
    return coordinator, run, candidate, source


def test_bundle_traces_the_delivered_body_texture_to_the_chosen_geometry(surfaced, tmp_path):
    coordinator, run, _, source = surfaced
    coordinator._run_d10(run)
    coordinator.store.save(run)
    bundle = tmp_path / "bundle"
    manifest = export_bundle(coordinator.store, run.run_id, bundle)
    provenance = manifest["generator"]["surface_provenance"]
    assert manifest["model"]["source_stage"] == "D10"
    assert provenance["source_stage"] == "D2" and provenance["selected_iteration"] == 1
    assert provenance["source_sha256"] == source.sha256 and provenance["source_evidence_id"] == source.evidence_id
    assert provenance["license_status"] == "not_evaluated" and not manifest["approval"]["release_eligible"]
    raw = (bundle / provenance["file"]).read_text(encoding="utf-8")
    diagnostics = json.loads(raw)["diagnostics"]
    assert diagnostics["texture_size"] == 4096 and diagnostics["source_revision"] == "abc123"
    assert diagnostics["weights"] == "unknown" and "private" not in raw
    repaint = manifest["generator"]["intermediate_repaint"]
    assert json.loads((bundle / repaint["file"]).read_text(encoding="utf-8"))["backend"] == "repaint_worker"
    assert verify_bundle(bundle) == []


@pytest.mark.parametrize("changed", ["input", "output", "reference"])
def test_bundle_refuses_changed_generator_provenance(surfaced, tmp_path, changed):
    coordinator, run, candidate, source = surfaced
    store = coordinator.store
    if changed == "reference":
        candidate.metrics["surface_source_sha256"] = "0" * 64
        store.save(run)
    else:
        item = source if changed == "input" else candidate
        store.artifact_path(run.run_id, item.relative_path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        export_bundle(store, run.run_id, tmp_path / "bundle")


def test_legacy_generator_event_cannot_identify_a_d2_retry_by_filename(surfaced, tmp_path):
    coordinator, run, candidate, _ = surfaced
    store = coordinator.store
    for key in ("surface_source_sha256", "surface_source_evidence_id", "surface"):
        candidate.metrics.pop(key)
    store.event(run, "stage_started", {"stage_id": "D9", "iteration": 1})
    store.event(run, "generator_surface_used", {"stage_id": "D9", "source": "model.glb"})
    bundle = tmp_path / "bundle"
    provenance = export_bundle(store, run.run_id, bundle)["generator"]["surface_provenance"]
    assert provenance["source_stage"] == "D2" and provenance["source_sha256"] is None
    assert provenance["selected_iteration"] is None
    assert json.loads((bundle / provenance["file"]).read_text(encoding="utf-8"))["diagnostics"]["backend"] == "unknown"


def test_a_sprite_run_still_repaints_because_sprites_are_drawn_from_the_painted_copy(tmp_path, monkeypatch) -> None:
    run, _, _, _ = _deliver(tmp_path, monkeypatch, has_texture=True, skin_writes=True, settings={"sprites": "on"})
    d8 = run.stage("D8")
    assert d8.state == "approved" and d8.metrics.get("method") != "generator_surface_v1"


@pytest.mark.parametrize("has_texture, policy", [(True, "always"), (False, "if_needed")])
def test_a_carrier_is_voxel_remeshed_from_the_first_cleanup(tmp_path, monkeypatch, has_texture, policy) -> None:
    """A TRELLIS.2 mesh comes as some 50,000 loose pieces welding cannot join; two end-to-end runs stopped on the hard
    gate unless a retry chose a voxel remesh (19 December). Only when the generator's mesh is what ships."""
    asked: list = []

    class Recording(FakeWorkerExecutor):
        def __call__(self, *args, **kwargs):
            request = next((item for item in [*args, *kwargs.values()] if hasattr(item, "operation_id")), None)
            if request is not None and request.operation_id == "blender.repair":
                asked.append(dict(request.parameters))
            return super().__call__(*args, **kwargs)

    _deliver(tmp_path, monkeypatch, has_texture=has_texture, skin_writes=True, workers=Recording)
    assert asked and asked[0]["manifold_policy"] == policy
    if has_texture:
        assert asked[0]["voxel_fraction"] == 0.008 and asked[0]["voxel_target_faces"] > 0
    # A rigging copy may treat more of the mesh as specks (a dwarf's 193 specks made 2.7% of it, 19 December).
    assert asked[0].get("specks_at_most") == (0.05 if has_texture else None)
