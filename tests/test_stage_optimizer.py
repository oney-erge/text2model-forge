"""The judge-and-optimizer loop: typed catalogs, proposal validation, repeat protection, blinded comparison."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from pydantic import ValidationError

from text2model_forge.referee import RefereeDecision, RefereeOutcome, plateau_reached
from text2model_forge.run_policy import BudgetPolicy, OptimizerPolicy, budget_report, effective_output_budget
from text2model_forge.stage_optimizer import (
    CATALOGS,
    EpisodeLog,
    GeometryPrepareInput,
    GeometrySetQuality,
    StageOptimizer,
    combine_blinded,
    overrides_signature,
    proposal_model,
)
from text2model_forge import repair
from text2model_forge.localdeploy import StructuredResponseError


class ScriptedClient:
    """Stands in for the LLM: returns the next scripted payload, validated through the real response model."""

    def __init__(self, *payloads) -> None:
        self.payloads = list(payloads)
        self.calls: list[dict] = []

    def request(self, *, model, messages, response_model, max_attempts, temperature, max_tokens):
        self.calls.append({"messages": messages, "schema": response_model.model_json_schema()})
        payload = self.payloads.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return response_model.model_validate(payload)


def test_reprojection_is_bounded_and_maps_to_live_surface_settings():
    from text2model_forge.stage_optimizer import SurfaceReproject, _surface_overrides
    action = SurfaceReproject(op="surface.reproject", flatten="none", edge_px=4, facing=0.5)
    assert _surface_overrides(action) == {"reference_flatten": "none", "reference_edge_px": 4,
                                          "reference_facing": 0.5, "surface_reuse_paint": False}
    with pytest.raises(ValidationError):
        SurfaceReproject(op="surface.reproject", flatten="none", edge_px=0, facing=0.1)


def test_supervisor_cannot_choose_an_unoffered_finding_operation_pair():
    from text2model_forge.supervisor import choose_repair

    class Client:
        def request(self, *, response_model, **kwargs):
            return response_model.model_validate({"target": "req_color_shield_blue",
                                                   "operation": "route.concept", "reason": "try"})
    options = [{"for_check": "req_color_shield_blue", "operation": "surface.reproject"},
               {"for_check": "req_part_shield", "operation": "route.concept"}]
    assert choose_repair(Client(), "local", options, {"findings": []}, []) is None


def test_optimizer_free_diagnosis_only_offers_the_active_painters_operations(tmp_path):
    client = ScriptedClient(proposal_payload({"op": "surface.retexture"}, root_cause="wrong_color"))
    optimizer = StageOptimizer(policy=OptimizerPolicy(), episode_path=tmp_path / "episodes.jsonl", model="local",
                               base_url="http://localhost", client=client)
    proposal = optimizer.propose(stage_id="D8", spec_summary={}, current_settings={}, numeric={}, review={},
                                 history=[], image_content=[], allowed_operations={"surface.retexture"})
    assert proposal.operation_id == "surface.retexture"
    schema = json.dumps(client.calls[0]["schema"])
    assert "surface.reproject" not in schema
    assert "surface.repaint" not in schema


def test_supervisor_context_is_bounded_valid_json_and_keeps_choices():
    from text2model_forge.context import supervisor_context

    options = [{"for_check": "req_color_shield_blue", "operation": "surface.reproject", "note": "x" * 10000}]
    context = {"findings": [{"requirement_id": "req_color_shield_blue", "detail": "y" * 10000}],
               "repairs": ["z" * 10000] * 30}
    encoded = supervisor_context(options, context, max_chars=1800)
    assert len(encoded) <= 1800
    parsed = json.loads(encoded)
    assert parsed["options"][0]["operation"] == "surface.reproject"
    assert parsed["context"]["findings"][0]["requirement_id"] == "req_color_shield_blue"


class ScriptedReferee:
    def __init__(self, *preferences) -> None:
        self.preferences = list(preferences)
        self.seen = []

    def review(self, evidence, *, image_content):
        self.seen.append(evidence)
        preferred = self.preferences.pop(0)
        return RefereeDecision(
            preferred=preferred, material_difference=preferred in {"a", "b"}, confidence="high", reason="scripted",
        )


def proposal_payload(action: dict, **extra) -> dict:
    return {
        "diagnosis": "The mesh is fragmented.",
        "expected_effect": "A single shell.",
        "root_cause": "fragmented_input",
        "confidence": 0.9,
        "action": action,
        **extra,
    }


def optimizer(tmp_path: Path, client, referee=None, **policy) -> StageOptimizer:
    return StageOptimizer(
        policy=OptimizerPolicy(**policy),
        episode_path=tmp_path / "optimizer" / "episodes.jsonl",
        model="test-model",
        base_url="http://unused",
        client=client,
        referee=referee,
        rng=random.Random(7),
    )


def ask(opt: StageOptimizer, stage_id="D3", **overrides):
    arguments = dict(
        stage_id=stage_id,
        spec_summary={"title": "Crate"},
        current_settings={"manifold_policy": "weld_only", "voxel_fraction": 0.006, "voxel_target_faces": 0, "component_policy": "auto"},
        numeric={"connected_components": 148},
        review={"summary": "fragmented"},
        history=[],
        image_content=[],
    )
    arguments.update(overrides)
    return opt.propose(**arguments)


VOXEL = {"op": "cleanup.set_voxel_remesh", "voxel_fraction": 0.003, "voxel_target_faces": 100000}


def test_every_stage_schema_is_a_closed_union_of_its_own_operations() -> None:
    for stage_id, catalog in CATALOGS.items():
        schema = proposal_model(catalog).model_json_schema()
        variants = {item["$ref"].split("/")[-1] for item in schema["properties"]["action"]["oneOf"]}
        assert variants == {op.__name__ for op in catalog.operations}, stage_id
        assert schema["additionalProperties"] is False


def test_operation_parameters_are_bounded() -> None:
    with pytest.raises(ValidationError):
        GeometrySetQuality(op="geometry.set_quality", octree_resolution=999, steps=20, cfg=6)
    with pytest.raises(ValidationError):
        GeometrySetQuality(op="geometry.set_quality", octree_resolution=256, steps=500, cfg=6)
    with pytest.raises(ValidationError):
        GeometryPrepareInput(op="geometry.prepare_input", alpha_erosion_px=40, padding_fraction=0.0)
    model = proposal_model(CATALOGS["D3"])
    with pytest.raises(ValidationError):  # an operation from another stage is not in this stage's union
        model.model_validate(proposal_payload({"op": "geometry.reseed"}))
    with pytest.raises(ValidationError):  # nor can the model invent one
        model.model_validate(proposal_payload({"op": "cleanup.run_python", "code": "import os"}))


def test_no_operation_can_relax_a_quality_gate() -> None:
    forbidden = ("maximum_material_change", "minimum_connected", "maximum_connected", "license", "lineage")
    for catalog in CATALOGS.values():
        for operation in catalog.operations:
            assert not any(token in name for name in operation.model_fields for token in forbidden), operation.__name__


def test_a_valid_proposal_becomes_typed_overrides(tmp_path: Path) -> None:
    opt = optimizer(tmp_path, ScriptedClient(proposal_payload(VOXEL)))
    proposal = ask(opt)
    assert proposal is not None and opt.usable(proposal)
    assert proposal.operation_id == "cleanup.set_voxel_remesh"
    # Choosing a voxel size turns the remesh on, otherwise the setting would do nothing.
    assert proposal.overrides == {"manifold_policy": "always", "voxel_fraction": 0.003, "voxel_target_faces": 100000}
    assert proposal.signature == overrides_signature(proposal.overrides)


def test_the_prompt_carries_the_evidence_the_history_and_the_rules(tmp_path: Path) -> None:
    client = ScriptedClient(proposal_payload(VOXEL))
    opt = optimizer(tmp_path, client)
    history = [{"iteration": 1, "signature": "x", "applied_overrides": {"voxel_fraction": 0.006}, "outcome": "regression"}]
    ask(opt, history=history)
    text = client.calls[0]["messages"][0]["content"][0]["text"]
    assert "connected_components" in text and "tried_corrections" in text and "regression" in text
    assert "cleanup.set_voxel_remesh" in text and "No operation can relax a quality gate" in text


def test_a_repeated_or_noop_correction_is_rejected_and_asked_again(tmp_path: Path) -> None:
    repeat = proposal_payload(VOXEL)
    different = proposal_payload({"op": "cleanup.set_component_policy", "component_policy": "none"})
    client = ScriptedClient(repeat, different)
    opt = optimizer(tmp_path, client)
    tried = {"signature": overrides_signature({"manifold_policy": "always", "voxel_fraction": 0.003, "voxel_target_faces": 100000})}
    proposal = ask(opt, history=[tried])
    assert proposal is not None and proposal.operation_id == "cleanup.set_component_policy"
    assert len(client.calls) == 2
    assert "already tried" in client.calls[1]["messages"][0]["content"][-1]["text"]

    noop = proposal_payload({"op": "cleanup.set_manifold_policy", "manifold_policy": "weld_only"})
    client = ScriptedClient(noop, noop)
    assert ask(optimizer(tmp_path / "b", client)) is None  # changes nothing twice: no usable proposal
    assert "changes nothing" in client.calls[1]["messages"][0]["content"][-1]["text"]


def test_give_up_and_low_confidence_are_not_applied(tmp_path: Path) -> None:
    gave_up = ask(optimizer(tmp_path, ScriptedClient(proposal_payload(VOXEL, give_up=True))))
    assert gave_up is not None and gave_up.give_up
    opt = optimizer(tmp_path / "x", ScriptedClient(proposal_payload(VOXEL, confidence=0.1)))
    assert not opt.usable(ask(opt))
    assert not opt.usable(None)


def test_an_unreachable_or_broken_model_yields_no_proposal_rather_than_an_error(tmp_path: Path) -> None:
    assert ask(optimizer(tmp_path, ScriptedClient(StructuredResponseError(["boom"])))) is None


def test_disabled_or_out_of_scope_stages_are_never_optimized(tmp_path: Path) -> None:
    assert ask(optimizer(tmp_path, ScriptedClient(), enabled=False)) is None
    opt = optimizer(tmp_path / "y", ScriptedClient(), stages=["D2"])
    assert not opt.active_for("D3") and opt.active_for("D2")
    assert ask(opt, stage_id="D3") is None
    assert not opt.active_for("D4")  # no catalog


def test_switching_backend_is_only_offered_when_there_is_another_backend(tmp_path: Path) -> None:
    opt = optimizer(tmp_path, ScriptedClient())
    _, only_one = opt.catalog_for("D2", available_backends=["hunyuan3d"])
    _, two = opt.catalog_for("D2", available_backends=["hunyuan3d", "trellis2.4b"])
    assert "GeometrySwitchBackend" not in {op.__name__ for op in only_one}
    assert "GeometrySwitchBackend" in {op.__name__ for op in two}


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (RefereeOutcome.material_improvement, RefereeOutcome.material_improvement, RefereeOutcome.material_improvement),
        (RefereeOutcome.regression, RefereeOutcome.regression, RefereeOutcome.regression),
        (RefereeOutcome.no_meaningful_difference, RefereeOutcome.no_meaningful_difference, RefereeOutcome.no_meaningful_difference),
        # A verdict that flips when only the option order changes is position bias.
        (RefereeOutcome.material_improvement, RefereeOutcome.regression, RefereeOutcome.uncertain),
        (RefereeOutcome.material_improvement, RefereeOutcome.uncertain, RefereeOutcome.uncertain),
    ],
)
def test_two_blinded_looks_must_agree(first, second, expected) -> None:
    assert combine_blinded(first, second) is expected


def test_the_referee_is_asked_twice_with_the_options_swapped(tmp_path: Path) -> None:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    # Whichever order is drawn first, a candidate that is genuinely better wins both looks.
    for rng_seed in range(6):
        referee = ScriptedReferee("b", "a")
        opt = optimizer(tmp_path / str(rng_seed), ScriptedClient(), referee=referee)
        opt.rng = random.Random(rng_seed)
        outcome, decisions = opt.compare(
            stage_id="D2", pair_id="run.d2.i02", candidate_image=image, incumbent_image=image,
            numeric={"faces": 100}, locked_invariants=["legs"],
        )
        assert len(decisions) == 2 and len(referee.seen) == 2
        assert {item.pair_id[-1] for item in referee.seen} == {"a", "b"}
        assert outcome in {RefereeOutcome.material_improvement, RefereeOutcome.regression, RefereeOutcome.uncertain}
    # Deterministic check with a fixed order: candidate is A first, then B.
    referee = ScriptedReferee("a", "b")
    opt = optimizer(tmp_path / "fixed", ScriptedClient(), referee=referee)
    opt.rng = type("R", (), {"random": lambda self: 0.0})()
    outcome, _ = opt.compare(
        stage_id="D2", pair_id="p", candidate_image=image, incumbent_image=image, numeric={}, locked_invariants=[]
    )
    assert outcome is RefereeOutcome.material_improvement


def test_the_episode_log_tracks_the_incumbent_and_plateau(tmp_path: Path) -> None:
    log = EpisodeLog(tmp_path / "optimizer" / "episodes.jsonl")
    assert log.incumbent("D2") is None
    log.append({"kind": "attempt", "stage_id": "D2", "iteration": 1, "outcome": "baseline", "incumbent_evidence_id": "d2-i01-diagnostic", "passed": False})
    log.append({"kind": "attempt", "stage_id": "D2", "iteration": 2, "outcome": "regression", "incumbent_evidence_id": "d2-i01-diagnostic", "passed": False})
    log.append({"kind": "attempt", "stage_id": "D3", "iteration": 1, "outcome": "baseline", "incumbent_evidence_id": "d3-i01-diagnostic"})
    assert log.incumbent("D2")["incumbent_evidence_id"] == "d2-i01-diagnostic"
    assert [row["iteration"] for row in log.read("D2")] == [1, 2]
    outcomes = log.outcomes("D2")  # "baseline" is not a referee outcome and is ignored
    assert outcomes == [RefereeOutcome.regression]
    assert not plateau_reached(outcomes, non_improvement_limit=2)
    assert plateau_reached([*outcomes, RefereeOutcome.no_meaningful_difference], non_improvement_limit=2)
    # Corrupt lines are skipped, not fatal.
    with (tmp_path / "optimizer" / "episodes.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{not json\n")
    assert len(log.read("D2")) == 2


def test_output_budgets_follow_the_intended_use_unless_set_explicitly() -> None:
    assert effective_output_budget(BudgetPolicy(), "Game-ready asset")["max_triangles"] == 100_000
    assert effective_output_budget(BudgetPolicy(), "Research or evaluation")["max_triangles"] is None
    assert effective_output_budget(BudgetPolicy(max_triangles=5_000), "Game-ready asset")["max_triangles"] == 5_000
    crate = budget_report(BudgetPolicy(), "Game-ready asset", triangles=357_084, glb_bytes=60 * 1024 * 1024)
    assert crate["within_budget"] is False
    assert "357,084 triangles" in crate["budget_problems"] and "60.0 MB" in crate["budget_problems"]
    assert budget_report(BudgetPolicy(), "Game-ready asset", triangles=50_000, glb_bytes=5 * 1024 * 1024)["within_budget"] is True
    assert budget_report(BudgetPolicy(), None, triangles=10**7, glb_bytes=None)["within_budget"] is True
    # A run that stopped before delivery has measured nothing: that is not "within budget".
    stopped = budget_report(BudgetPolicy(), "Game-ready asset", triangles=None, glb_bytes=None)
    assert stopped["within_budget"] is None and stopped["budget_problems"] == ""
    # What could be measured and failed still counts as over.
    partial = budget_report(BudgetPolicy(), "Game-ready asset", triangles=None, glb_bytes=60 * 1024 * 1024)
    assert partial["within_budget"] is False


def test_the_episode_row_json_round_trips_proposals(tmp_path: Path) -> None:
    opt = optimizer(tmp_path, ScriptedClient(proposal_payload(VOXEL)))
    proposal = ask(opt)
    opt.log.append({"kind": "proposal", "stage_id": "D3", "iteration": 1, "proposal": proposal.as_record()})
    row = opt.log.read("D3")[0]
    assert row["proposal"]["overrides"]["voxel_fraction"] == 0.003
    json.dumps(row)


def test_the_model_cannot_name_a_backend_that_cannot_run(tmp_path: Path) -> None:
    """The first live run: the judge proposed Hunyuan3D, which was not installed, and the stage crashed."""
    opt = optimizer(tmp_path, ScriptedClient())
    catalog, operations = opt.catalog_for("D2", available_backends=["instantmesh.large", "trellis2.4b"])
    switch = next(op for op in operations if op.__name__ == "GeometrySwitchBackend")
    backend_schema = switch.model_json_schema()["properties"]["backend"]
    assert (backend_schema.get("enum") or [backend_schema.get("const")]) == ["trellis2.4b"]  # the one in use is not an option
    model = proposal_model(catalog, operations)
    ok = proposal_payload({"op": "geometry.switch_backend", "backend": "trellis2.4b"}, root_cause="backend_weakness")
    assert model.model_validate(ok).action.backend == "trellis2.4b"
    with pytest.raises(ValidationError):
        model.model_validate(proposal_payload({"op": "geometry.switch_backend", "backend": "hunyuan3d"}, root_cause="backend_weakness"))
    # With nothing to switch to, the operation is not offered at all.
    _, alone = opt.catalog_for("D2", available_backends=["instantmesh.large"])
    assert "GeometrySwitchBackend" not in {op.__name__ for op in alone}


def test_a_cached_schema_never_offers_another_runs_backends(tmp_path: Path) -> None:
    """The cache was keyed by operation names, so whichever backend list was built first won for every later run."""
    opt = optimizer(tmp_path, ScriptedClient())
    wide = opt.catalog_for("D2", available_backends=["instantmesh.large", "hunyuan3d", "trellis2.4b"])
    proposal_model(*wide)
    narrow = proposal_model(*opt.catalog_for("D2", available_backends=["instantmesh.large", "trellis2.4b"]))
    with pytest.raises(ValidationError):
        narrow.model_validate(proposal_payload({"op": "geometry.switch_backend", "backend": "hunyuan3d"}, root_cause="backend_weakness"))


def test_a_review_that_reports_confidence_as_a_percentage_still_counts() -> None:
    """The 27B reviewer answered "confidence": 100, and D10 recorded that the reviewer had not answered at all."""
    from text2model_forge.studio_qwen import AutomaticAssessment

    answer = {"goal_satisfied": False, "summary": "Strands between the legs."}
    assert AutomaticAssessment.model_validate({**answer, "confidence": 95}).confidence == 0.95
    assert AutomaticAssessment.model_validate({**answer, "confidence": 0.7}).confidence == 0.7
    with pytest.raises(ValidationError):
        AutomaticAssessment.model_validate({**answer, "confidence": 150})
    assert AutomaticAssessment.model_json_schema()["properties"]["confidence"]["maximum"] == 1



def test_the_model_is_never_asked_for_a_seed_and_code_draws_a_new_one(tmp_path: Path) -> None:
    """Asked for one, the 9B chose 42 eight times and 12345678 three times in the 27 November runs."""
    assert "seed" not in proposal_model(CATALOGS["D2"]).model_json_schema()["$defs"]["GeometryReseed"]["properties"]
    reseed = proposal_payload({"op": "geometry.reseed"}, root_cause="fragmented_geometry")
    client = ScriptedClient(reseed, dict(reseed))
    opt = optimizer(tmp_path, client)
    first = ask(opt, stage_id="D2", current_settings={"seed": 7132026})
    second = ask(opt, stage_id="D2", current_settings={"seed": 7132026})
    assert isinstance(first.overrides["seed"], int) and first.overrides["seed"] != 7132026
    assert first.overrides["seed"] != second.overrides["seed"]


def _card(failed: str = "sheets") -> dict:
    return {
        "stage": "D2",
        "where_you_are": {"this_stage": "turns the approved concept image into a raw 3D mesh",
                          "its_input": "the approved concept", "repaired_later": "cleanup removes specks"},
        "failed_checks": [{"id": failed, "requirement": "no thin sheets or webs between parts", "severity": "critical",
                           "observed": "2 thin sheet-like regions"}],
        "passed_critical_checks": ["supports: measured 3 supports at ground level"],
        "unsettled_checks": [],
        "normal_here_not_defects": ["connected_components", "watertight"],
        "upstream": {},
        "history": ["attempt 1 (first attempt): failed sheets"],
        "options": [{"operation": "geometry.set_quality", "for_check": failed, "cause": "gaps closed at low resolution",
                     "record": "fixed the check 2 of 2 times in recorded campaigns"},
                    {"operation": "geometry.reseed", "for_check": failed, "cause": "gaps closed at low resolution",
                     "record": "no recorded outcome yet"}],
    }


def test_the_preset_arm_takes_the_first_listed_change_without_asking_the_model(tmp_path: Path) -> None:
    client = ScriptedClient()
    opt = optimizer(tmp_path, client, chooser="preset")
    proposal = ask(opt, stage_id="D2", current_settings={"octree_resolution": 384, "steps": 20, "cfg": 8.0}, card=_card())

    assert proposal.operation_id == "geometry.set_quality" and proposal.target_check == "sheets"
    assert proposal.overrides == {"octree_resolution": 256, "steps": 30, "cfg": 5.5}
    assert client.calls == [] and opt.usable(proposal)
    # Tried once, the next listed change is taken.
    again = ask(opt, stage_id="D2", current_settings={"octree_resolution": 256, "steps": 30, "cfg": 5.5},
                history=[{"applied_overrides": proposal.overrides, "signature": proposal.signature}], card=_card())
    assert again.operation_id == "geometry.reseed"
    assert ask(optimizer(tmp_path, client, chooser="retry"), stage_id="D2", card=_card()) is None


def test_with_a_failure_card_the_model_chooses_among_fitting_changes_and_names_its_target(tmp_path: Path) -> None:
    quality = {"op": "geometry.set_quality", "octree_resolution": 384, "steps": 30, "cfg": 7.5}
    client = ScriptedClient(proposal_payload(quality, target_check="sheets", root_cause="noisy_surface"))
    opt = optimizer(tmp_path, client)
    proposal = ask(opt, stage_id="D2", current_settings={"octree_resolution": 256, "steps": 20, "cfg": 8.0},
                   numeric={"connected_components": 1542, "watertight": False}, card=_card())

    assert proposal.target_check == "sheets" and proposal.overrides["octree_resolution"] == 384
    schema = client.calls[0]["schema"]
    offered = {item["$ref"].split("/")[-1] for item in schema["properties"]["action"]["oneOf"]}
    assert offered == {"GeometrySetQuality", "GeometryReseed"}  # not backend switching or input preparation
    target = schema["properties"]["target_check"]
    assert target.get("enum", [target.get("const")]) == ["sheets"]  # only a failed check can be targeted
    prompt = client.calls[0]["messages"][0]["content"][0]["text"]
    assert "normal_here_not_defects" in prompt and "fixed the check 2 of 2 times" in prompt
    assert "numeric_diagnostics" not in prompt  # the raw, unlabelled metric dump is gone


def test_a_route_back_to_the_concept_carries_what_the_new_drawing_must_show(tmp_path: Path) -> None:
    """The model chooses to go back; the playbook words the drawing. Asked to write it, the 9B put identifiers, two
    viewing angles and its own instructions into the image prompt."""
    route = {"op": "route.concept"}
    assert set(proposal_model(CATALOGS["D3"]).model_json_schema()["$defs"]["RouteConcept"]["properties"]) == {"op"}
    client = ScriptedClient(proposal_payload(route, target_check="supports", root_cause="hidden_in_concept"))
    card = _card("supports")
    card["options"] = [{"operation": "route.concept", "for_check": "supports", "cause": "a counted part hidden",
                        "record": "no recorded outcome yet"}]
    proposal = ask(optimizer(tmp_path, client), stage_id="D3", card=card)
    assert proposal.overrides == {"route_to": "D1", **repair.route_wording("D3", "supports")}
    assert "none in front of another" in proposal.overrides["concept_show"][0]


def test_repair_context_keeps_the_brief_and_binds_an_operation_to_its_target(tmp_path: Path) -> None:
    card = _card()
    card["failed_checks"].append({"id": "supports", "requirement": "four posts", "severity": "critical",
                                  "observed": "two extra posts"})
    card["options"].append({"operation": "route.concept", "for_check": "supports", "cause": "occluded post",
                            "record": "no recorded outcome yet"})
    quality = {"op": "geometry.set_quality", "octree_resolution": 384, "steps": 30, "cfg": 7.5}
    client = ScriptedClient(proposal_payload(quality, target_check="supports", root_cause="noisy_surface"),
                            proposal_payload(quality, target_check="sheets", root_cause="noisy_surface"))
    proposal = ask(optimizer(tmp_path, client), stage_id="D2", card=card,
                   spec_summary={"brief": "a crate with four posts and intentional slat gaps"})
    assert proposal.target_check == "sheets"
    assert len(client.calls) == 2
    assert "intentional slat gaps" in client.calls[0]["messages"][0]["content"][0]["text"]


def test_empty_repair_shortlist_cannot_offer_unrelated_operations(tmp_path: Path) -> None:
    card = _card()
    card["options"] = []
    client = ScriptedClient()
    assert ask(optimizer(tmp_path, client), stage_id="D2", card=card) is None
    assert not client.calls


def test_remesh_that_already_ran_at_the_face_cap_requires_a_real_change(tmp_path: Path) -> None:
    # Both 300k and 100k become 50k. if_needed already voxelized this non-manifold crate.
    same = {**VOXEL, "voxel_fraction": 0.0048, "voxel_target_faces": 300000}
    client = ScriptedClient(proposal_payload(same), proposal_payload(VOXEL))
    settings = {"manifold_policy": "if_needed", "voxel_remesh_applied": True, "voxel_fraction": 0.0048,
                "voxel_target_faces": 50000, "voxel_face_cap": 50000}
    chosen = ask(optimizer(tmp_path, client), current_settings=settings)
    assert len(client.calls) == 2
    assert chosen.overrides["voxel_fraction"] == 0.003
    assert "voxel_face_cap" in client.calls[0]["messages"][0]["content"][0]["text"]

    # On an already-manifold input, forcing the first remesh really does change the work.
    settings["voxel_remesh_applied"] = False
    client = ScriptedClient(proposal_payload(same))
    assert ask(optimizer(tmp_path, client), current_settings=settings).overrides["voxel_fraction"] == 0.0048
