"""Independent export checks run without a Blender or Unity installation."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest


def test_clip_selection_cannot_fall_back_to_another_action_with_a_shared_prefix():
    from scripts.check_reference_playback import activate

    def track(name):
        action = SimpleNamespace(name=name)
        return SimpleNamespace(name=name, strips=[SimpleNamespace(action=action)], mute=False)

    a, b = track("perform.cut"), track("perform")
    owner = SimpleNamespace(animation_data=SimpleNamespace(nla_tracks=[a, b], action=a.strips[0].action))
    activate(owner, "perform")
    assert owner.animation_data.action is b.strips[0].action
    with pytest.raises(ValueError, match="missing or ambiguous"):
        activate(owner, "unavailable")


def test_views_follow_the_equipped_hand_for_any_attack_name():
    from scripts.check_reference_playback import camera_offsets

    right, left = camera_offsets("hand_r"), camera_offsets("hand_l")
    for name in ("front", "side", "back", "grip", "oblique"):
        np.testing.assert_allclose(left[name], np.array(right[name]) * [-1, 1, 1])
    assert left["oblique"][0] > 0 and right["oblique"][0] < 0


def test_weapon_filter_retains_a_crossing_triangle_even_with_all_vertices_outside():
    from scripts.check_reference_playback import overlap_candidates

    xyz = np.array([[-2, 0, 0], [2, 0, 0], [0, 2, 0], [-2, 2, 0], [2, 2, 0]])
    faces = np.array([[0, 1, 2], [2, 3, 4]])
    candidates = overlap_candidates(xyz, faces, -np.ones(3), np.ones(3))
    np.testing.assert_array_equal(candidates, faces[:1])


def test_jump_requires_both_boot_surfaces_on_landing_even_when_floor_sample_is_low():
    from scripts.check_reference_playback import boot_flight

    times = np.arange(0, 2.01, .01)
    heights = np.full((len(times), 2), .001)
    heights[130:171] = .18
    phase = dict(id="vault", action="jump", start=1, end=2, rate=1)
    row = boot_flight(times, heights, phase)
    assert row["two_boot_landing"] and row["airborne_s"] == pytest.approx(.40)
    heights[171:, 1] = .08
    assert not boot_flight(times, heights, phase)["two_boot_landing"]
    heights[:, 0] = .001
    assert boot_flight(times, heights, phase)["airborne_s"] == 0


def test_cape_review_requires_the_final_morph_mesh_and_sampled_surface():
    from text2model_forge.asset_language.build_review import _cloth_verified

    final = dict(samples=480, fps=240, accepted_for_preview=True, frames_with_triangle_overlap=0, frames_with_self_contact=0)
    record = dict(part="mantle", sha256="abc", frames=60,
                  surface_collision=dict(accepted_for_preview=True, post_export=final))
    assert _cloth_verified([record], "mantle", "abc")
    assert not _cloth_verified([record], "cape", "abc")
    assert not _cloth_verified([record], "mantle", "changed")
    final["frames_with_self_contact"] = 1
    assert not _cloth_verified([record], "mantle", "abc")
    final["frames_with_self_contact"] = 0
    final["frames_with_triangle_overlap"] = 1
    assert not _cloth_verified([record], "mantle", "abc")
    del record["surface_collision"]["post_export"]
    assert not _cloth_verified([record], "mantle", "abc")


def test_playback_binds_imported_comparison_to_the_skin_checkpoint(tmp_path):
    from text2model_forge.asset_language.build_review import review_build
    from text2model_forge.asset_language.syntax import parse

    program = parse('asset 1 guard "Imported skin"\npart hero skin - - human reference\nphase rest wait hero 1 1 wait')
    (tmp_path / "program.json").write_text(program.model_dump_json())
    (tmp_path / "asset.glb").write_bytes(b"render")
    (tmp_path / "skinned.glb").write_bytes(b"replacement")
    (tmp_path / "build.json").write_text(json.dumps({
        "revision": program.revision, "asset_sha256": hashlib.sha256(b"render").hexdigest(),
        "source_sha256": "source", "image_sha256": None,
    }))
    review = tmp_path / "review"
    review.mkdir()
    (review / "comparison.png").write_bytes(b"board")
    (review / "review.json").write_text(json.dumps({
        "input_kind": "rigged-glb", "raw": {"sha256": "source"}, "image_sha256": None,
        "bound_sha256": hashlib.sha256(b"original").hexdigest(),
        "comparison_sha256": hashlib.sha256(b"board").hexdigest(),
    }))
    with pytest.raises(ValueError, match="different imported skin"):
        review_build(tmp_path, tmp_path / "replay")


@pytest.mark.parametrize("override", [{"attachment_socket": "hand_r"}, {"cloth_part": None}])
def test_unity_preflight_cannot_drop_the_cape_or_switch_a_left_handed_socket(tmp_path, override):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell required for the Unity staging script")
    program = {
        "asset": "guard",
        "parts": [{"id": "stick", "kind": "rigid_held", "socket": "hand_l"},
                  {"id": "cloak", "kind": "cloth"}],
        "phases": [{"id": "swat", "action": "swing", "target": "stick", "seconds": 1, "rate": 1}],
    }
    digest = hashlib.sha256(b"test export").hexdigest()
    windows = [{"foot": foot, "start_s": 0, "end_s": 1} for foot in ("foot_l", "foot_r")]
    build = {"asset_sha256": digest, "walk_contacts": {"windows": windows}}
    manifest = {"source_sha256": digest, "attachment_part": "stick", "attachment_socket": "hand_l",
                "cloth_part": "cloak", "clips": [{"clip": "guard.swat"}], **override}
    for name, contents in (("build", build), ("program", program), ("actions", manifest)):
        (tmp_path / f"{name}.json").write_text(json.dumps(contents))
    source = tmp_path / "asset.glb"
    source.write_bytes(b"test export")
    script = Path(__file__).resolve().parents[1] / "examples/asset-language/unity/Test-ForgeActions.ps1"
    dest = tmp_path / "project"
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-Build", str(tmp_path),
         "-Destination", str(dest), "-Editor", str(source)],
        capture_output=True, timeout=15,
    )
    assert result.returncode and not dest.exists()
    assert b"equipment, socket or cloth" in result.stderr
