"""Production D9 must measure the joined prop, even when the D1 body was unarmed."""

import numpy as np
import pytest

from test_delivered import write_glb
from test_studio import footman_spec
from text2model_forge.articulation.delivered import delivery_blockers, measure
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb
from text2model_forge.autonomy import release_status
from text2model_forge.export_bundle import find_deliverable
from text2model_forge.studio_models import StudioEvidence, StudioHumanDecision, StudioRun, StudioStageState


def _joined(path, *, offset=0, wrong=False, tag="forge_equipment_0"):
    body = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], float)
    sword = np.array([[-0.03, 0, 0], [0.03, 0, 0], [0, 0.4, 0]], float)
    sword[:, 0] += offset
    joints = np.tile([1, 0, 0, 0], (6, 1))
    if wrong:
        joints[3:, 0] = 0
    write_glb(path, np.vstack((body, sword)), [[0, 1, 2], [3, 4, 5]], joints,
              np.tile([1, 0, 0, 0], (6, 1)), heads=[(0, 0, 0), (0, 0, 0)])
    doc, binary = _unpack_glb(path.read_bytes())
    doc["nodes"][2]["name"] = "hand_l"
    doc["materials"] = [{"name": tag}]
    doc["accessors"][1]["count"] = 3
    doc["accessors"].append({**doc["accessors"][1], "byteOffset": 12})
    primitives = doc["meshes"][0]["primitives"]
    primitives.append({**primitives[0], "material": 0, "indices": len(doc["accessors"]) - 1})
    path.write_bytes(_pack_glb(doc, binary))
    return measure(path, frames=5, carried=False, attachments=[
        {"equipment_id": "sword", "bone": "hand_l", "mode": "hand", "description": "A short sword"},
    ])


@pytest.mark.parametrize("tag", ["forge_equipment_0", "prop paint"])
def test_separate_animated_prop_measures_exact_triangles_and_arm(tmp_path, tag):
    result = _joined(tmp_path / "character.glb", tag=tag)
    assert result["pieces"] == [{"equipment_id": "sword", "kind": "held", "bone": "hand_l", "vertices": 3}]
    assert result["actions"]["bend"]["grip_gap_lower_bound_h"] == [0]
    assert not delivery_blockers(result, footman_spec().equipment[:1], separate=True)
    assert delivery_blockers(result, footman_spec().equipment, separate=True)  # the shield is missing


@pytest.mark.parametrize("change,reason", [
    ({"wrong": True}, "weighted"), ({"offset": 3.0}, "grip outside"), ({"tag": "body"}, "material slots"),
])
def test_wrong_joint_detached_grip_and_missing_geometry_cannot_pass(tmp_path, change, reason):
    result = _joined(tmp_path / "bad.glb", **change)
    assert any(reason in issue for issue in delivery_blockers(result, footman_spec().equipment[:1], separate=True))


def test_two_handed_item_requires_measured_support_and_unarmed_assets_do_not(tmp_path):
    result = _joined(tmp_path / "character.glb")
    sword = footman_spec().equipment[0]
    sword.description = "A two-handed sword"
    assert "second hand" in delivery_blockers(result, [sword], separate=True)[0]
    result["actions"]["bend"]["second_hand_gap_lower_bound_h"] = {"sword": 0.45}
    assert "second hand" in delivery_blockers(result, [sword], separate=True)[0]
    result["actions"]["bend"]["second_hand_gap_lower_bound_h"] = {"sword": 0}
    assert not delivery_blockers(result, [sword], separate=True)
    assert not delivery_blockers({"actions": {"idle": {"pieces": []}}, "pieces": []}, [], separate=False)


def test_multiple_fused_candidates_are_unresolved_even_if_both_move_rigidly():
    parts = [{"bone": "hand_l", "kind": "held", "vertices": 100}] * 2
    result = {"actions": {"idle": {"pieces": [0, 0]}}, "pieces": parts}
    assert "possible pieces" in delivery_blockers(result, footman_spec().equipment[:1], separate=False)[0]


def test_legacy_approval_does_not_substitute_for_a_measured_join():
    model = StudioEvidence(evidence_id="model", label="Character", relative_path="out.glb",
                           media_type="model/gltf-binary", sha256="a" * 64, metrics={"role": "candidate_runtime_glb"})
    d9 = StudioStageState(stage_id="D9", label="Delivery", gate_required=False, state="approved", iteration=1,
                          evidence=[model])
    d10 = StudioStageState(stage_id="D10", label="Runtime", gate_required=True, state="approved",
                           human_decisions=[StudioHumanDecision(decision_id="yes", decision="approve")])
    run = StudioRun(run_id="old", description="Guard", stages=[d9, d10], spec=footman_spec())
    assert find_deliverable(run)[2] == "candidate"
    assert not release_status(run)["release_eligible"]
    d9.evidence.append(StudioEvidence(
        evidence_id="motion", label="Measured", relative_path="motion.json",
        media_type="application/json", sha256="b" * 64,
        metrics={"role": "delivery_measurement", "iteration": 1, "source_glb_sha256": model.sha256,
                 "automatic_gate_passed": True},
    ))
    assert find_deliverable(run)[2] == "delivered"
    assert release_status(run)["release_eligible"]
