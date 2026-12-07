"""D2.1 builder tools: taxonomy and captions, coverage, Objaverse licences, keypoint fitting, asset import."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import clip_world, joint_positions
from text2model_forge.learn import objaverse_rights as rights
from text2model_forge.learn.asset_import import import_animated
from text2model_forge.learn.curation import coverage, taxonomy as T
from text2model_forge.learn.keypoint_fit import K, canonicalize, fit
from text2model_forge.learn.synth.briefs import EXAMPLES
from text2model_forge.learn.synth.engine import synthesize
from text2model_forge.learn.synth.program import parse
from text2model_forge.learn.synth.rigs import make_rig


@pytest.mark.parametrize(("text", "family", "actions", "style"), [
    ("walk forward", "humanoid", ["walk_forward"], "neutral"),
    ("Chicken Walk", "humanoid", ["walk_forward"], "animal:chicken"),
    ("walk backwards slowly", "humanoid", ["walk_backward"], "neutral"),
    ("sneaky walk", "humanoid", ["walk_forward"], "sneaky"),
    ("flap arms like a bird", "humanoid", ["gesture"], "animal:bird"),
    ("a fox trots", "quadruped", ["trot"], "neutral"),
    ("the crow flies", "bird", ["fly_flap"], "neutral"),
    ("archer draws a bow and shoots", "humanoid", ["shoot_bow"], "neutral"),
    ("shooting arrows with a longbow", "humanoid", ["shoot_bow"], "neutral"),
    ("bows deeply to the audience", "humanoid", [], "neutral"),
    ("hit by an arrow and falls", "humanoid", ["hit_react", "fall"], "neutral"),
    ("an eagle dives", "bird", ["dive"], "neutral"),
])
def test_actions_and_styles_are_proposed_from_text(text, family, actions, style) -> None:
    assert T.propose_actions(text, family) == actions
    assert T.detect_style(text, family) == style


def test_captions_are_words_only() -> None:
    text = T.caption("humanoid", "walk_forward", style="sneaky", speed="quickly", direction="forward", turn_deg=-70)
    assert text == "A person walks sneakily quickly forward, turning right."
    assert not any(ch.isdigit() for ch in T.caption("quadruped", "gallop", style="animal:horse"))


def test_coverage_counts_cells_against_targets(tmp_path: Path) -> None:
    rows = [{"family": "humanoid", "action": "walk_forward", "group_id": f"g{n % 25}", "source_id": "cmu"} for n in range(1200)]
    rows += [{"family": "quadruped", "action": "trot", "group_id": "d6-1", "source_id": "d6", "lineage": {"synthetic": {"kind": "llm-program"}}}]
    result = coverage.compute(rows)
    cell = {(c["family"], c["action"]): c for c in result["cells"]}
    assert cell[("humanoid", "walk_forward")]["status"] == "met"
    assert cell[("quadruped", "trot")]["synthetic"] == 1 and cell[("quadruped", "trot")]["status"] == "short"
    assert result["work_list"][0]["tier"] == "A" and coverage.heatmap(result, tmp_path / "c.png").exists()


def test_objaverse_licences_resolve_per_object(tmp_path: Path) -> None:
    a, b, c, d = "a" * 32, "b" * 32, "c" * 32, "d" * 32
    shards = {"object-paths.json.gz": {a: "glbs/000-001/a.glb", b: "glbs/000-001/b.glb", c: "glbs/000-002/c.glb", d: "glbs/000-002/d.glb"},
              "metadata/000-001.json.gz": {a: {"license": "by", "name": "Fox", "user": {"username": "ann"}, "viewerUrl": "u/a"},
                                           b: {"license": "by-nc", "name": "Cat"}},
              "metadata/000-002.json.gz": {c: {"license": "cc0", "name": "Rig", "tags": [{"name": "mixamo"}]},
                                           d: {"license": "by-sa", "name": "Owl"}}}
    fetched = []

    def fetch(url: str) -> bytes:
        name = url.split("/main/", 1)[1]
        fetched.append(name)
        return gzip.compress(json.dumps(shards[name]).encode())

    out = rights.resolve([a, b, c, d, "e" * 24], tmp_path, fetch=fetch)
    assert out[a]["bucket"] == "commercial" and "by ann" in out[a]["attribution"]
    assert out[b]["bucket"] == "research" and out[c]["bucket"] == "excluded" and out[d]["bucket"] == "research"
    assert out["e" * 24]["bucket"] == "unresolved"
    rights.resolve([a], tmp_path, fetch=fetch)
    assert fetched.count("object-paths.json.gz") == 1, "shards are cached"


def _coco(spec, clip) -> np.ndarray:
    p = joint_positions(clip_world(spec, clip))
    at = {j.semantic: p[:, i] for i, j in enumerate(spec.joints) if j.semantic}
    kp = np.zeros((len(p), 17, 3))
    for side, s in (("l", 1), ("r", -1)):
        for part, name in (("thigh", "hip"), ("calf", "knee"), ("foot", "ankle"), ("upper_arm", "shoulder"),
                           ("lower_arm", "elbow"), ("hand", "wrist")):
            kp[:, K[f"{side}_{name}"]] = at[f"{part}_{side}"]
        kp[:, K[f"{side}_ear"]] = at["head"] + np.array([s * 0.07, 0, 0])
        kp[:, K[f"{side}_eye"]] = at["head"] + np.array([s * 0.03, -0.08, 0.03])
    kp[:, K["nose"]] = at["head"] + np.array([0, -0.1, 0])
    return kp


def test_keypoints_fit_round_trips_from_a_y_up_centimetre_frame() -> None:
    spec0 = make_rig("humanoid", seed=3)
    clip0, _ = synthesize(parse(EXAMPLES["humanoid"][1])[0], spec0)
    kp = _coco(spec0, clip0)
    aist_like = kp[..., [0, 2, 1]] * np.array([1, 1, -1]) * 100.0
    canon = canonicalize(aist_like, unit_m=0.01)
    spec, clip = fit(canon, fps=30.0)
    limbs = [K[n] for n in ("l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_knee", "r_knee", "l_ankle", "r_ankle")]
    error = np.linalg.norm(_coco(spec, clip)[:, limbs] - canon[:, limbs], axis=-1)
    assert error.mean() < 0.02 and error.max() < 0.04


def test_asset_import_needs_a_recorded_licence() -> None:
    with pytest.raises(ValueError, match="licence"):
        import_animated("x.fbx", blender="blender", family="quadruped", licence="")
