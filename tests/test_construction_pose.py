import hashlib
import json

import pytest
from PIL import Image, ImageDraw

from text2model_forge.asset_language.construction_pose import assess_pose
from text2model_forge.asset_language.syntax import read
from text2model_forge.cli import main
from text2model_forge.hashing import sha256_file, sha256_json


def _figure(tmp_path, *, scale=1, bridge=False, on_hip=False, cut_arm=False, crop=False):
    width, height = 240, 320
    mask = Image.new("L", (width, height))
    draw = ImageDraw.Draw(mask)
    draw.ellipse((98, 10, 142, 64), fill=255)
    draw.rectangle((88, 54, 152, 166), fill=255)
    coords = [(120, 32)] * 33
    for side, sign in enumerate((1, -1)):
        shoulder, elbow = (120 + sign * 25, 62), (120 + sign * 55, 105)
        wrist = (155, 133) if on_hip and not side else (120 + sign * 73, 149)
        hand = (141, 146) if on_hip and not side else (120 + sign * 80, 168)
        hip, knee, ankle = [(120 + sign * d, y) for d, y in ((17, 153), (22, 222), (26, 282))]
        toe = (ankle[0] + sign * 9, 298)
        draw.line((shoulder, elbow, wrist, hand), fill=255, width=18)
        draw.line((hip, knee, ankle, toe), fill=255, width=25)
        for i, pair in enumerate((shoulder, elbow, wrist, hand, hand, hand, hip, knee, ankle, ankle, toe)):
            coords[11 + side + 2 * i] = pair
    if bridge:
        draw.rectangle((145, 151, 200, 164), fill=255)
    if cut_arm:
        draw.rectangle((156, 112, 204, 135), fill=0)
    if crop:
        draw.rectangle((135, 291, 161, 319), fill=255)
    image = Image.new("RGBA", mask.size, "white")
    image.putalpha(mask)
    path = tmp_path / "cutout.png"
    image.resize((width * scale, height * scale), Image.Resampling.NEAREST).save(path)
    points = [{"x": x / width, "y": y / height, "visibility": .99, "presence": .99}
              for x, y in coords]
    return path, {"image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "pose": points}


@pytest.mark.parametrize("scale", [1, 3])
def test_clear_pose_is_scale_independent_and_serializable(tmp_path, scale):
    report = assess_pose(*_figure(tmp_path, scale=scale))
    assert report["blockers"] == []
    assert report["sides"]["left"]["hand_clearance_fraction"] > .05
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("setting,blocker", [
    ("bridge", "hand_torso_contact"),
    ("on_hip", "hand_torso_contact"),
    ("cut_arm", "occluded_chain"),
    ("crop", "cropped_body"),
])
def test_mask_can_reject_high_confidence_landmarks(tmp_path, setting, blocker):
    report = assess_pose(*_figure(tmp_path, **{setting: True}))
    assert blocker in report["blockers"]


def test_lost_or_invalid_landmarks_and_stale_cutouts_fail_closed(tmp_path):
    image, points = _figure(tmp_path)
    points["pose"][13]["visibility"] = .35
    assert "uncertain_pose" in assess_pose(image, points)["blockers"]
    points["pose"][13]["x"] = float("nan")
    report = assess_pose(image, points)
    assert "invalid_pose" in report["blockers"]
    json.dumps(report, allow_nan=False)
    points["image_sha256"] = "0" * 64
    assert "image_mismatch" in assess_pose(image, points)["blockers"]


def test_missing_hand_extent_or_forearm_cannot_pass_on_visibility_alone(tmp_path):
    image, points = _figure(tmp_path)
    for i in (17, 19, 21):
        points["pose"][i] = points["pose"][15].copy()
    assert "foreshortened_chain" in assess_pose(image, points)["blockers"]
    points["pose"][15]["x"] = 1.2
    assert "cropped_landmarks" in assess_pose(image, points)["blockers"]


def test_projected_finger_gaps_are_evidence_only(tmp_path):
    path, points = _figure(tmp_path)
    merged = assess_pose(path, points)
    assert merged["sides"]["left"]["silhouette"]["three_lobe_samples"] == 0
    assert not merged["blockers"]
    with Image.open(path) as source:
        changed = source.copy()
    draw = ImageDraw.Draw(changed)
    for x in (198, 207, 216):
        draw.line(((200, 166), (x, 191)), fill="white", width=4)
    changed.save(path)
    points["image_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    separated = assess_pose(path, points)
    assert separated["sides"]["left"]["silhouette"]["three_lobe_samples"] > 3
    assert not separated["blockers"]


def test_unsupported_wrist_is_not_hidden_by_mean_bone_coverage(tmp_path):
    path, points = _figure(tmp_path)
    with Image.open(path) as source:
        cutout = source.copy()
    ImageDraw.Draw(cutout).rectangle((191, 147, 195, 151), fill=(0, 0, 0, 0))
    cutout.save(path)
    points["image_sha256"] = sha256_file(path)
    report = assess_pose(path, points)
    assert min(report["sides"]["left"]["chain_coverage"].values()) > .90
    assert "unsupported_wrist" in report["blockers"]
    assert not report["sides"]["right"]["blockers"]


def _receipts(folder, **figure_options):
    image, points = _figure(folder, **figure_options)
    image.rename(folder / "construction.png")
    program = folder / "actor.forge"
    program.write_text('asset 1 subject "A guard"\npart root skin - - biped green\n'
                       'protect root left_eye\nprotect root right_eye\n')
    workflow = {"fixture": True}
    manifest = {
        "schema_version": 1, "status": "needs_review", "backend": "z_image_turbo",
        "program_revision": read(program).revision, "image_sha256": points["image_sha256"],
        "assessment": {"hard_requirements_satisfied": True},
        "workflow": workflow, "workflow_sha256": sha256_json(workflow),
    }
    (folder / "construction.json").write_text(json.dumps(manifest))
    points["pose_world"] = [dict(p, z=0.) for p in points["pose"]]
    points["eye_pixels"] = {"left_iris": [125, 27], "right_iris": [115, 27]}
    landmarks = folder / "observed.json"
    landmarks.write_text(json.dumps(points))
    return ["program", "inspect-pose", str(folder), "--landmarks", str(landmarks), "--program", str(program)]


def test_pose_cli_pins_image_observations_and_program_without_approval(tmp_path, capsys):
    args = _receipts(tmp_path)
    result = tmp_path / "screen.json"
    assert main([*args, "--out", str(result)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(result.read_bytes())
    assert report["status"] == "needs_review" and not report["visual_approval"]
    assert report["landmarks_sha256"] == sha256_file(tmp_path / "observed.json")
    assert report["image_sha256"] == sha256_file(tmp_path / "construction.png")
    assert report["construction_sha256"] == sha256_file(tmp_path / "construction.json")
    assert report["sides"]["left"]["wrist_visibility"] == .99
    assert main([*args, "--out", str(result)]) == 2
    assert main([*args, "--landmarks-sha256", report["landmarks_sha256"]]) == 0
    capsys.readouterr()
    with (tmp_path / "observed.json").open("a") as stream:
        stream.write("\n")
    assert main([*args, "--landmarks-sha256", report["landmarks_sha256"]]) == 1
    assert "landmarks_mismatch" in json.loads(capsys.readouterr().out)["blockers"]


@pytest.mark.parametrize("problem", [
    "folded_arm", "program_mismatch", "construction_image_mismatch", "image_mismatch",
    "invalid_pose_world", "protected_eyes", "invalid_construction", "uncertain_pose",
])
def test_cli_blocks_stale_files_and_unusable_pose_receipts(tmp_path, capsys, problem):
    args = _receipts(tmp_path, on_hip=problem == "folded_arm")
    landmarks = tmp_path / "observed.json"
    receipt = tmp_path / "construction.json"
    points, manifest = json.loads(landmarks.read_bytes()), json.loads(receipt.read_bytes())
    if problem == "program_mismatch":
        manifest["program_revision"] = "a" * 64
    elif problem == "construction_image_mismatch":
        manifest["image_sha256"] = "b" * 64
    elif problem == "image_mismatch":
        points["image_sha256"] = "c" * 64
    elif problem == "invalid_pose_world":
        points["pose_world"].pop()
    elif problem == "protected_eyes":
        del points["eye_pixels"]["right_iris"]
    elif problem == "invalid_construction":
        manifest["workflow"]["fixture"] = False
    elif problem == "uncertain_pose":
        points["pose"][15]["visibility"] = .1
    landmarks.write_text(json.dumps(points))
    receipt.write_text(json.dumps(manifest))
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert problem in report["blockers"]
    assert report["status"] == "blocked" and not report["visual_approval"]
