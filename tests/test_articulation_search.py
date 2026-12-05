import math

import numpy as np
import pytest

from text2model_forge.articulation.cli import _fixture
from text2model_forge.articulation.repair import RepairProposal, apply_repair, request_repair
from text2model_forge.articulation.probes import probe_joint
from text2model_forge.articulation.search import SearchRequest, _positions, optimize
from text2model_forge.articulation.skinning import rigid_residual, skin_vertices


def test_search_reaches_a_known_kinematic_target_reproducibly():
    rig, request = _fixture()
    first = optimize(rig, request)
    second = optimize(rig, request)
    assert first.status == "target_reached"
    assert first.best.goal_errors[0] < 0.01
    assert first.best.parameters["hinge"] == pytest.approx(math.pi / 2, abs=0.01)
    assert first.model_dump() == second.model_dump()
    assert len(first.candidates) == request.iterations * request.population


def test_oscillator_primitive_closes_the_cycle_and_recovers_amplitude():
    rig, request = _fixture()
    data = request.model_dump()
    data["primitive"] = "oscillator"
    data["goals"][0]["time_fraction"] = 0.25
    result = optimize(rig, SearchRequest.model_validate(data))
    assert result.status == "target_reached"
    assert result.best.parameters["hinge"] == pytest.approx(math.pi / 2, abs=0.02)
    amplitude = np.array([result.best.parameters["hinge"]])
    for t in (0.0, 1.0):
        closed = _positions(request.variables, amplitude, t, primitive="oscillator")
        assert closed["hinge"] == pytest.approx(0.0, abs=1e-12)
    peak = _positions(request.variables, amplitude, 0.25, primitive="oscillator")
    assert peak["hinge"] == pytest.approx(math.pi / 2, abs=0.02)


def test_cycles_are_only_meaningful_for_the_oscillator_primitive():
    _, request = _fixture()
    data = request.model_dump()
    data["cycles"] = 2
    with pytest.raises(ValueError, match="oscillator primitive"):
        SearchRequest.model_validate(data)


def test_contact_cannot_be_overridden_by_a_good_goal():
    rig, request = _fixture()
    data = request.model_dump()
    data["iterations"] = 2
    data["population"] = 8
    data["contacts"] = [{"joint_id": "tip", "position": [10, 10, 10], "tolerance": 0.01,
                          "start_fraction": 0, "end_fraction": 1}]
    result = optimize(rig, SearchRequest.model_validate(data))
    assert result.status == "no_feasible_candidate"
    assert result.best is None
    assert all(not candidate.feasible for candidate in result.candidates)


def test_bounds_and_unknown_targets_are_rejected_before_search():
    rig, request = _fixture()
    data = request.model_dump()
    data["variables"][0]["upper"] = 2.1
    with pytest.raises(ValueError, match="exceed the rig joint limits"):
        optimize(rig, SearchRequest.model_validate(data))
    data = request.model_dump()
    data["goals"][0]["joint_id"] = "not_a_joint"
    with pytest.raises(ValueError, match="unknown joint"):
        optimize(rig, SearchRequest.model_validate(data))


def test_skinning_keeps_single_owner_rigid_and_detects_distortion():
    rig, _ = _fixture()
    points = np.array([[1., 0, 0], [1., 1, 0], [1., 0, 1]])
    weights = np.ones((3, 1))
    np.testing.assert_allclose(skin_vertices(rig, points, ["hinge"], weights, {}), points, atol=1e-12)
    posed = skin_vertices(rig, points, ["hinge"], weights, {"hinge": 1})
    assert rigid_residual(points, posed)["max_error"] < 1e-12
    posed[0] *= 2
    assert rigid_residual(points, posed)["max_error"] > 0.1
    with pytest.raises(ValueError, match="sum to one"):
        skin_vertices(rig, points, ["hinge"], weights * 0.5, {})


def test_active_probe_reports_a_rigid_link_without_claiming_quality():
    rig, _ = _fixture()
    points = np.array([[1., 0, 0], [1., 1, 0], [1., 0, 1]])
    report = probe_joint(rig, points, np.array([[0, 1], [1, 2], [2, 0]]), ["hinge"],
                         np.ones((3, 1)), "hinge", [0, 1], rigid_regions={"tool": np.ones(3, dtype=bool)})
    assert len(report) == 2
    assert report[1]["edge_strain"]["edges_over_twice_rest_length"] == 0
    assert report[1]["rigid_regions"]["tool"]["max_error"] < 1e-12


def test_structured_repair_cannot_change_constraints_or_use_unrelated_evidence():
    rig, request = _fixture()
    result = optimize(rig, request)
    proposal = RepairProposal(diagnosis="recenter", candidate_iteration=0, candidate_index=0,
                              adjustments=[{"joint_id": "hinge", "value": 1}])
    revised = apply_repair(rig, request, result, proposal)
    assert revised.variables[0].initial == 1
    assert revised.goals == request.goals
    assert revised.variables[0].lower == request.variables[0].lower
    assert revised.contacts == request.contacts
    proposal.adjustments[0].value = 2.1
    with pytest.raises(ValueError, match="existing variable bounds"):
        apply_repair(rig, request, result, proposal)
    with pytest.raises(ValueError, match="does not match"):
        apply_repair(rig, revised, result, proposal)


def test_reviewer_gets_numeric_evidence_and_returns_a_validated_restart():
    rig, request = _fixture()
    result = optimize(rig, request)

    class Reviewer:
        def request(self, **kwargs):
            assert kwargs["model"] == "test-model"
            assert "candidates=" in kwargs["messages"][0]["content"][0]["text"]
            return RepairProposal(diagnosis="recenter", candidate_iteration=0, candidate_index=0,
                                  adjustments=[{"joint_id": "hinge", "value": 1}])

    _, revised = request_repair(rig, request, result, client=Reviewer(), model="test-model")
    assert revised.variables[0].initial == 1
