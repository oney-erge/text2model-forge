"""Image-first projects: a reference image is cut out deterministically and becomes the D1 concept candidate."""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from patience import PATIENCE

from test_autonomy_pipeline import blender_machine_config, build, wait_for_completion, wait_for_gate  # noqa: F401
from test_studio import CHAIR_DESCRIPTION, ChairQwen, FakeComfy
from text2model_forge.source_image import SubjectCutoutError, alpha_statistics, extract_subject_cutout


def save(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def gradient_background(size=(240, 320), top=(200, 205, 215), bottom=(170, 180, 195)) -> Image.Image:
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    for y in range(size[1]):
        mix = y / (size[1] - 1)
        draw.line([(0, y), (size[0], y)], fill=tuple(round(a + (b - a) * mix) for a, b in zip(top, bottom)))
    return image


def test_a_subject_on_a_plain_gradient_background_is_cut_out_and_keeps_enclosed_detail(tmp_path: Path) -> None:
    image = gradient_background()
    draw = ImageDraw.Draw(image)
    draw.rectangle([70, 60, 170, 280], fill=(120, 60, 30))  # the subject
    draw.ellipse([105, 120, 135, 150], fill=(185, 192, 205))  # a hole the same colour as the backdrop, enclosed
    source = save(image, tmp_path / "ref.png")
    stats = extract_subject_cutout(source, tmp_path / "cutout.png")
    cutout = Image.open(tmp_path / "cutout.png")
    assert cutout.mode == "RGBA" and cutout.size == (240, 320)
    assert cutout.getpixel((120, 200))[3] > 240  # subject kept
    assert cutout.getpixel((10, 10))[3] < 16 and cutout.getpixel((230, 310))[3] < 16  # backdrop gone
    assert cutout.getpixel((120, 135))[3] > 240  # the enclosed hole is not reachable from the border, so it stays
    assert stats["cutout_method"] == "plain_background" and stats["meaningful_alpha"] is True
    assert 0.2 < stats["opaque_fraction"] < 0.5


def test_a_green_skinned_subject_survives_because_the_cutout_does_not_key_on_colour(tmp_path: Path) -> None:
    """The reason image-first does not reuse the green-screen path: an orc is green."""
    image = Image.new("RGB", (240, 320), (245, 245, 240))
    draw = ImageDraw.Draw(image)
    draw.ellipse([60, 40, 180, 300], fill=(60, 140, 55))  # green skin
    source = save(image, tmp_path / "orc.png")
    extract_subject_cutout(source, tmp_path / "cutout.png")
    cutout = Image.open(tmp_path / "cutout.png")
    assert cutout.getpixel((120, 170))[3] > 240 and cutout.getpixel((120, 170))[:3] == (60, 140, 55)
    assert cutout.getpixel((5, 5))[3] < 16


def test_a_png_with_its_own_transparency_uses_it(tmp_path: Path) -> None:
    rgba = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).rectangle([50, 50, 150, 190], fill=(200, 30, 30, 255))
    original = save(rgba, tmp_path / "ref_rgba.png")
    flat = save(rgba.convert("RGB"), tmp_path / "ref_rgb.png")  # what the pipeline stores as the concept image
    stats = extract_subject_cutout(flat, tmp_path / "cutout.png", rgba_path=original)
    assert stats["cutout_method"] == "alpha"
    cutout = Image.open(tmp_path / "cutout.png")
    assert cutout.getpixel((100, 120))[3] > 240 and cutout.getpixel((10, 10))[3] < 16


def test_a_busy_background_fails_closed_with_a_reason_and_a_way_forward(tmp_path: Path) -> None:
    import random

    rng = random.Random(3)
    noise = Image.new("RGB", (200, 200))
    noise.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(200 * 200)])
    with pytest.raises(SubjectCutoutError, match="not plain enough") as error:
        extract_subject_cutout(save(noise, tmp_path / "busy.png"), tmp_path / "cutout.png")
    assert "background already removed" in str(error.value)
    assert not (tmp_path / "cutout.png").exists()


def test_a_subject_that_matches_the_background_or_fills_the_frame_is_refused(tmp_path: Path) -> None:
    blank = save(Image.new("RGB", (120, 120), (240, 240, 240)), tmp_path / "blank.png")
    with pytest.raises(SubjectCutoutError, match="almost nothing"):
        extract_subject_cutout(blank, tmp_path / "a.png")
    full = Image.new("RGB", (120, 120), (240, 240, 240))
    ImageDraw.Draw(full).rectangle([0, 0, 119, 119], fill=(10, 10, 10))
    ImageDraw.Draw(full).rectangle([0, 0, 119, 2], fill=(240, 240, 240))  # a thin border strip reads as backdrop
    with pytest.raises(SubjectCutoutError):
        extract_subject_cutout(save(full, tmp_path / "full.png"), tmp_path / "b.png")


def test_alpha_statistics_report_the_same_figures_as_the_green_screen_path(tmp_path: Path) -> None:
    rgba = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).rectangle([25, 25, 75, 75], fill=(1, 2, 3, 255))
    stats = alpha_statistics(save(rgba, tmp_path / "x.png"))
    assert set(stats) == {"width", "height", "transparent_fraction", "opaque_fraction", "meaningful_alpha"}
    assert stats["meaningful_alpha"] is True and 0.2 < stats["opaque_fraction"] < 0.3


# ------------------------------------------------------------------------------------------------ pipeline


class ReferenceQwen(ChairQwen):
    briefs: list[str] = []

    def describe_reference(self, image_path: Path) -> str:
        return "A brown wooden chair seen from the front, four straight legs."

    def compile_spec(self, description: str):
        ReferenceQwen.briefs.append(description)
        return super().compile_spec(description)


class RecordingComfy(FakeComfy):
    """Counts renders, so a test can prove that no concept was generated."""

    renders = 0

    def generate(self, *, workflow, destination, timeout_seconds=900):
        RecordingComfy.renders += 1
        return super().generate(workflow=workflow, destination=destination, timeout_seconds=timeout_seconds)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_an_image_first_project_builds_from_the_reference_without_rendering_a_concept(tmp_path: Path) -> None:
    ReferenceQwen.briefs = []
    chair = gradient_background((200, 280))
    ImageDraw.Draw(chair).rectangle([50, 40, 150, 250], fill=(110, 70, 35))
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, worker = build(tmp_path, executor, qwen=ReferenceQwen())
        RecordingComfy.renders = 0
        coordinator._comfy_factory = lambda run: RecordingComfy()
        run = store.create("img-first", CHAIR_DESCRIPTION, {"source_image": "source/reference.png"})
        save(chair, store.run_root("img-first") / "source" / "reference.png")
        coordinator.submit("img-first")
        gate = wait_for_gate(store, "img-first", "D1")

        assert RecordingComfy.renders == 0  # no concept was rendered: the reference image is the candidate
        d1 = gate.stage("D1")
        candidate = next(item for item in d1.evidence if item.metrics.get("operation_id") == "source_image")
        assert candidate.metrics["alpha_origin"] == "source_cutout" and candidate.metrics["concept_backend"] == "source_image"
        assert candidate.metrics["selectable"] is True
        assert "reference image shows" in ReferenceQwen.briefs[0] and "four straight legs" in ReferenceQwen.briefs[0]
        assert gate.stage("D1").message.startswith("Your reference image")
        alpha = next(item for item in d1.evidence if item.evidence_id == f"{candidate.evidence_id}-geometry-ready-alpha")

        store.decide("img-first", "D1", "approve", "That is the one.", candidate.evidence_id)
        coordinator.submit("img-first")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("img-first").stage("D2").state != "approved":
            time.sleep(0.05)
        run = store.load("img-first")

    seed = next(item for item in run.stage("D2").evidence if item.evidence_id == "d2-i01-rgba-seed")
    # D2 consumed the reference's own cutout, byte for byte, not a green-screen derivation of the concept.
    assert seed.sha256 == alpha.sha256
    assert run.stage("D2").state == "approved"


def test_rejecting_the_reference_falls_back_to_generating_concepts(tmp_path: Path) -> None:
    chair = gradient_background((200, 280))
    ImageDraw.Draw(chair).rectangle([50, 40, 150, 250], fill=(110, 70, 35))
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, qwen=ReferenceQwen())
        store.create("img-reject", CHAIR_DESCRIPTION, {"source_image": "source/reference.png"})
        save(chair, store.run_root("img-reject") / "source" / "reference.png")
        coordinator.submit("img-reject")
        wait_for_gate(store, "img-reject", "D1")
        store.decide("img-reject", "D1", "reject", "Make the shield larger.", None)
        coordinator.submit("img-reject")
        gate = wait_for_gate(store, "img-reject", "D1")
    operations = {item.metrics.get("operation_id") for item in gate.stage("D1").evidence if item.metrics.get("iteration") == 2}
    assert "source_image" not in operations and operations & {"regenerate_complete_asset", None}
    assert gate.stage("D1").iteration == 2


def test_a_supplied_picture_is_never_routed_back_to_the_concept(tmp_path: Path, monkeypatch) -> None:
    """Going back to D1 would only take the same picture in again, so the change is not even offered."""
    import json

    from test_autonomy_pipeline import optimizer_for
    from test_stage_optimizer import ScriptedClient, proposal_payload
    from text2model_forge.asset_judge import CheckResult

    monkeypatch.setattr(
        "text2model_forge.studio_pipeline.evaluate_measured",
        lambda check, values: CheckResult(check=check, result="fail" if check.id == "supports" else "pass",
                                          detail="measured 5 supports at ground level", confidence=0.99),
    )
    ReferenceQwen.briefs = []
    chair = gradient_background((200, 280))
    ImageDraw.Draw(chair).rectangle([50, 40, 150, 250], fill=(110, 70, 35))
    reseed = proposal_payload({"op": "geometry.reseed"}, target_check="supports", root_cause="backend_weakness")
    client = ScriptedClient(*[dict(reseed) for _ in range(6)])
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, qwen=ReferenceQwen(),
                                      optimizer_factory=optimizer_for(tmp_path, client))
        coordinator.measured_gates = True
        store.create("img-route", CHAIR_DESCRIPTION, {"source_image": "source/reference.png",
                                                      "autonomy": {"level": 3}})
        save(chair, store.run_root("img-route") / "source" / "reference.png")
        coordinator.submit("img-route")
        run = wait_for_completion(store, "img-route")

    episodes = [json.loads(line) for line in (tmp_path / "studio" / "runs" / "img-route" / "optimizer" /
                                              "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    offered = [item["operation"] for row in episodes if row.get("kind") == "proposal" and row.get("card")
               for item in row["card"]["options"]]
    assert offered and set(offered) == {"geometry.reseed"}
    assert not any(d.decision == "rollback" for stage in run.stages for d in stage.human_decisions)
