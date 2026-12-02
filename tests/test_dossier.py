from text2model_forge.requirements import Requirement, RequirementResult
from text2model_forge.studio_models import new_studio_run


def test_dossier_finds_a_regression_on_current_lineage():
    from text2model_forge.dossier import build_dossier

    run = new_studio_run("dossier-test", "a blue shield")
    run.requirements = [Requirement(id="req_color_shield_blue", kind="color", text="blue shield",
                                    subject="shield", value="blue")]
    first, later = run.stage("D1"), run.stage("D8")
    first.state = later.state = "approved"
    first.iteration = later.iteration = 1
    first.requirement_results = [RequirementResult(requirement_id=run.requirements[0].id, stage_id="D1",
                                                    result="pass", iteration=1)]
    later.requirement_results = [RequirementResult(requirement_id=run.requirements[0].id, stage_id="D8",
                                                    result="fail", iteration=1, detail="brown")]
    dossier = build_dossier(run)
    assert dossier.findings[0].kind == "regression"
    assert dossier.findings[0].owner == "D8"
    later.state = "pending"  # invalidated evidence is never used as the current lineage
    assert build_dossier(run).findings == []


def test_unverifiable_requirement_is_never_proposed_for_repair():
    from text2model_forge.dossier import build_dossier

    run = new_studio_run("unverifiable-test", "something")
    run.requirements = [Requirement(id="req_style_something", kind="style", text="something",
                                    subject="something", verifier="none", unverifiable="no observable test")]
    stage = run.stage("D8")
    stage.state = "approved"
    stage.requirement_results = [RequirementResult(requirement_id=run.requirements[0].id,
                                                   stage_id="D8", result="fail")]
    assert not build_dossier(run).findings[0].repairable


def test_concept_anchors_bind_colour_and_box_to_the_selected_image(tmp_path):
    from PIL import Image
    from text2model_forge.anchors import capture_anchors

    image = tmp_path / "concept.png"
    Image.new("RGBA", (60, 60), (0, 30, 220, 255)).save(image)
    requirement = Requirement(id="req_color_shield_blue", kind="color", text="blue shield",
                              subject="shield", value="blue")
    anchors = capture_anchors(image, image, [requirement], tmp_path / "anchors",
                              lambda subject, path: [100, 100, 800, 800])
    assert len(anchors.image_sha256) == 64
    assert anchors.parts[0].box == (100, 100, 800, 800)
    assert anchors.parts[0].dominant_rgb == (0, 30, 220)
    assert (tmp_path / "anchors" / anchors.parts[0].crop).is_file()
    assert len(anchors.parts[0].crop_sha256) == 64


def test_dossier_snapshot_tracks_the_latest_committed_revision(tmp_path):
    import json
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path)
    run = store.create("snapshot", "A small statue")
    run.stage("D1").state = "approved"
    store.save(run)
    snapshot = json.loads((store.run_root(run.run_id) / "dossier.json").read_text(encoding="utf-8"))
    assert snapshot["run_revision"] == run.revision
    assert snapshot["stages"]["D1"]["state"] == "approved"


def test_dossier_identifies_the_hash_bound_artifact_for_an_automatic_stage():
    from text2model_forge.dossier import build_dossier
    from text2model_forge.studio_models import StudioEvidence

    run = new_studio_run("automatic-stage", "a blue shield")
    requirement = Requirement(id="req_color_shield_blue", kind="color", text="blue shield", subject="shield", value="blue")
    run.requirements = [requirement]
    stage = run.stage("D8")
    stage.state = "approved"
    stage.iteration = 1
    stage.evidence = [StudioEvidence(evidence_id="surface-master", label="surface", relative_path="surface.blend",
                                     media_type="application/x-blender", sha256="a" * 64)]
    stage.requirement_results = [RequirementResult(requirement_id=requirement.id, stage_id="D8", result="pass",
                                                   iteration=1, artifact="a" * 64)]
    selected = build_dossier(run).stages["D8"]
    assert selected.selected_evidence_id == "surface-master"
    assert selected.selected_sha256 == "a" * 64
