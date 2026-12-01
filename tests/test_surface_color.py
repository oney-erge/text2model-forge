import numpy as np
import pytest


def test_ciede2000_matches_a_published_reference_pair():
    from text2model_forge.surface_color import delta_e_2000

    first = np.array([[50.0, 2.6772, -79.7751]])
    second = np.array([[50.0, 0.0, -82.7485]])
    assert delta_e_2000(first, second)[0] == pytest.approx(2.0425, abs=0.0002)


def test_surface_measurement_respects_the_common_mask():
    from PIL import Image
    from text2model_forge.surface_color import measure_front

    reference = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
    result = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
    result.putpixel((0, 0), (0, 0, 255, 0))
    measurement = measure_front(reference, result)
    assert measurement["pixels"] == 63
    assert measurement["median_delta_e_2000"] == pytest.approx(0.0)


def test_part_colour_measurement_reports_mismatch_and_unknown_for_missing_box(tmp_path):
    from PIL import Image
    from text2model_forge.anchors import capture_anchors
    from text2model_forge.requirements import Requirement
    from text2model_forge.surface_part_measurements import measure_parts

    ref, rendered = tmp_path / "reference.png", tmp_path / "albedo.png"
    Image.new("RGBA", (64, 64), (0, 30, 220, 255)).save(ref)
    Image.new("RGBA", (64, 64), (140, 80, 20, 255)).save(rendered)
    req = Requirement(id="req_color_shield_blue", kind="color", text="blue shield", subject="shield", value="blue")
    anchor = capture_anchors(ref, ref, [req], tmp_path / "anchors", lambda *_: [100, 100, 900, 900])
    result = measure_parts(anchor, [req], rendered, lambda *_: [100, 100, 900, 900])
    assert result.parts[0].result == "fail"
    assert result.parts[0].delta_e_2000 >= 20
    missing = measure_parts(anchor, [req], rendered, lambda *_: None)
    assert missing.parts[0].result == "unknown"


def test_part_measurement_does_not_confuse_a_gray_rim_with_the_blue_field(tmp_path):
    from PIL import Image, ImageDraw
    from text2model_forge.anchors import capture_anchors
    from text2model_forge.requirements import Requirement
    from text2model_forge.surface_part_measurements import measure_parts

    reference, target = tmp_path / "reference.png", tmp_path / "target.png"
    Image.new("RGBA", (100, 100), (5, 47, 110, 255)).save(reference)
    image = Image.new("RGBA", (100, 100), (145, 145, 145, 255))
    ImageDraw.Draw(image).rectangle((20, 20, 79, 79), fill=(5, 47, 110, 255))
    image.save(target)
    requirement = Requirement(id="req_color_shield_blue", kind="color", text="blue shield", subject="shield", value="blue")
    anchors = capture_anchors(reference, reference, [requirement], tmp_path / "anchor", lambda *_: [0, 0, 1000, 1000])
    observation = measure_parts(anchors, [requirement], target, lambda *_: [0, 0, 1000, 1000]).parts[0]
    assert observation.result == "pass"
    assert observation.matching_color_share > 0.3


def test_color_measurement_cannot_claim_a_material_is_verified(tmp_path):
    from PIL import Image
    from text2model_forge.anchors import capture_anchors
    from text2model_forge.requirements import Requirement
    from text2model_forge.surface_part_measurements import measure_parts

    reference, target = tmp_path / "reference.png", tmp_path / "target.png"
    Image.new("RGBA", (64, 64), (110, 65, 30, 255)).save(reference)
    Image.new("RGBA", (64, 64), (110, 65, 30, 255)).save(target)
    req = Requirement(id="req_material_stool_wood", kind="material", text="wooden stool", subject="stool", value="wood")
    anchors = capture_anchors(reference, reference, [req], tmp_path / "anchors", lambda *_: [0, 0, 1000, 1000])
    observed = measure_parts(anchors, [req], target, lambda *_: [0, 0, 1000, 1000]).parts[0]
    assert observed.delta_e_2000 == pytest.approx(0.0)
    assert observed.result == "unknown"
    assert "material" in observed.reason.lower()


def test_coordinator_attaches_hash_bound_advisory_part_observations(tmp_path):
    import json
    from PIL import Image
    from text2model_forge.anchors import capture_anchors
    from text2model_forge.requirements import Requirement
    from text2model_forge.studio_models import StudioHumanDecision
    from text2model_forge.studio_pipeline import StudioCoordinator
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path)
    run = store.create("part-test", "A blue shield")
    req = Requirement(id="req_color_shield_blue", kind="color", text="blue shield", subject="shield", value="blue")
    run.requirements = [req]
    root = store.run_root(run.run_id)
    concept = root / "concept.png"
    Image.new("RGBA", (64, 64), (0, 30, 220, 255)).save(concept)
    store.evidence(run, "D1", concept, evidence_id="concept", label="concept", media_type="image/png")
    run.stage("D1").human_decisions.append(StudioHumanDecision(decision_id="decision", decision="approve",
                                                               selected_evidence_id="concept"))
    anchors = capture_anchors(concept, concept, [req], root / "anchors", lambda *_: [0, 0, 1000, 1000])
    anchor_path = root / "anchors/anchors.json"
    anchor_path.write_text(anchors.model_dump_json(), encoding="utf-8")
    store.evidence(run, "D1", anchor_path, evidence_id="anchors", label="anchors", media_type="application/json",
                   metrics={"role": "concept_anchors", "source_evidence_id": "concept"})
    surface = root / "surface"
    surface.mkdir()
    albedo = surface / "albedo.png"
    Image.new("RGBA", (64, 64), (150, 80, 20, 255)).save(albedo)
    report = surface / "surface_validation.json"
    report.write_text(json.dumps({"albedo_front": str(albedo)}), encoding="utf-8")
    coordinator = object.__new__(StudioCoordinator)
    coordinator.store = store
    coordinator._qwen_factory = lambda _: type("Locator", (), {"locate_part": staticmethod(lambda *_: [0, 0, 1000, 1000])})()
    coordinator._capture_surface_observations(run, surface, report)
    result = json.loads(report.read_text(encoding="utf-8"))["part_color_observations"]
    assert result["authoritative"] is False
    assert result["parts"][0]["result"] == "fail"
    assert len(result["parts"][0]["target_crop_sha256"]) == 64
    assert (surface / result["parts"][0]["target_crop"]).is_file()
    assert any(e.metrics.get("role") == "surface_part_observations" for e in run.stage("D8").evidence)
    card = {"concept_anchors": [anchors.parts[0].model_dump(mode="json")],
            "part_color_observations": result["parts"]}
    images = coordinator._context_images(run, run.stage("D8"), None, card)
    assert images[0]["text"] == "Selected concept part"
    assert images[2]["text"] == "Same part on the current unlit surface"
    (surface / result["parts"][0]["target_crop"]).write_bytes(b"modified")
    fallback = coordinator._context_images(run, run.stage("D8"), None, card)
    assert fallback[0]["text"].startswith("Approved concept reference")


def test_delivery_observations_render_the_delivered_glb(tmp_path):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from PIL import Image
    from text2model_forge.anchors import capture_anchors
    from text2model_forge.requirements import Requirement
    from text2model_forge.studio_models import StudioHumanDecision
    from text2model_forge.studio_pipeline import StudioCoordinator
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path)
    run = store.create("delivery-color", "A blue shield")
    req = Requirement(id="req_color_shield_blue", kind="color", text="blue shield", subject="shield", value="blue")
    run.requirements = [req]
    root = store.run_root(run.run_id)
    concept = root / "concept.png"
    Image.new("RGBA", (64, 64), (0, 30, 220, 255)).save(concept)
    store.evidence(run, "D1", concept, evidence_id="concept", label="concept", media_type="image/png")
    run.stage("D1").human_decisions.append(StudioHumanDecision(decision_id="approved", decision="approve",
                                                               selected_evidence_id="concept"))
    anchors = capture_anchors(concept, concept, [req], root / "anchors", lambda *_: [0, 0, 1000, 1000])
    anchor_path = root / "anchors/anchors.json"
    anchor_path.write_text(anchors.model_dump_json(), encoding="utf-8")
    store.evidence(run, "D1", anchor_path, evidence_id="anchors", label="anchors", media_type="application/json",
                   metrics={"role": "concept_anchors", "source_evidence_id": "concept"})
    surface = root / "surface"
    (surface / "verification").mkdir(parents=True)
    (surface / "surface_config.json").write_text("{}", encoding="utf-8")
    (surface / "verification/views.json").write_text(json.dumps({"views": [{"yaw_deg": 0, "index": 3}]}), encoding="utf-8")
    master = surface / "master.blend"
    master.write_bytes(b"master")
    store.evidence(run, "D8", master, evidence_id="master", label="master", media_type="application/x-blender",
                   metrics={"role": "surface_master"})
    candidate = root / "delivered.glb"
    candidate.write_bytes(b"delivered model")
    called = []

    def fake_render(command, *, timeout):
        called.append(command)
        work = Path(command[command.index("--work") + 1]) / "views"
        work.mkdir(parents=True)
        Image.new("RGBA", (64, 64), (150, 80, 20, 255)).save(work / "view_03.png")
        return SimpleNamespace(returncode=0, stderr="")

    coordinator = object.__new__(StudioCoordinator)
    coordinator.store = store
    coordinator._configured_blender = lambda: Path("blender")
    coordinator._run_script = fake_render
    coordinator._qwen_factory = lambda _: type("Locator", (), {"locate_part": staticmethod(lambda *_: [0, 0, 1000, 1000])})()
    coordinator._capture_delivery_observations(run, candidate)
    assert str(candidate) in called[0]
    assert any(e.metrics.get("role") == "surface_part_observations" for e in run.stage("D10").evidence)
