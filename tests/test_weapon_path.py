"""The authored curves, rig rehearsal and measured target share one numeric contract."""

import json
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.motion_score import profile, resolve_beats, sample_program
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import expanded_source, parse, parse_patch, read
from text2model_forge.asset_language.weapon_trace import cutting_edge, describe
from text2model_forge.asset_language.weapon_tuning import fit_pitch


SOURCE = """asset 1 guard "Guard the gate"
part armour skin - - metal blue
part sabre rigid_held armour hand_l sword steel
phase advance walk armour 2 1 approach
phase slash swing sabre 1.5 1.5 cut
motion sabre auto
"""


def test_resolved_example_is_editable_without_project_state():
    path = Path(__file__).resolve().parents[1]/"examples/asset-language/armour/plate-vector.forge"
    program = read(path)
    assert parse(expanded_source(program)) == program
    implicit = parse(path.read_text().split("beat approach")[0])
    assert parse(expanded_source(implicit)) == program


@pytest.mark.parametrize("shape,kind", [("sword", "sword"), ("flamberge", "sword"), ("mace", "mace"), ("staff", "staff")])
def test_profile_curves_are_unit_length_with_pinned_joins_and_physical_times(shape, kind):
    p = parse(SOURCE.replace("sword", shape))
    assert profile(p) == kind
    result = describe(p)
    assert result["seconds"] == 3
    rows = [b for b in result["beats"] if b["phase"] == "slash"]
    assert [b["time_s"] for b in rows] == pytest.approx([2+b["t"] for b in rows])
    t = np.linspace(0, 3, 1001)
    data = sample_program(p, t)
    np.testing.assert_allclose(np.linalg.norm(data["aim"], axis=1), 1., atol=1e-9)
    assert data["sink"].min() >= 0
    assert data["sink"].max() < .121
    at = sample_program(p, [2-1e-6, 2., 2+1e-6])
    for values in at.values():
        np.testing.assert_allclose(values[[0, 2]], values[[1, 1]], atol=1e-9)
    if kind == "sword":
        assert np.all(data["aim"][t <= 2, 2] < -.2)
        assert data["turn"].min() < -20 < 20 < data["turn"].max()
    if kind == "staff":
        assert data["aim"][0, 2] > .9


@pytest.mark.parametrize("beat,problem", [
    ("other .51 grip 0 1 0 aim 1 0 0", "too close"),
    ("start .3 grip 0 1 0 aim 1 0 0", "start and end"),
    ("start 0 grip 0 1 0 aim 1 0 0", "discontinuous"),
    ("draw .14 grip 0 1 0 aim -.32 -.9 .32", "opposite aims"),
])
def test_sparse_override_cannot_break_the_resolved_program(beat, problem):
    with pytest.raises(ValueError, match=problem):
        resolve_beats(parse(SOURCE + f"beat slash {beat} turn 0 sink 0 lean 0"))


def test_rigid_edge_is_aligned_with_transverse_cut_velocity():
    p = parse(SOURCE)
    t = np.linspace(0., 3., 301)
    wrist = np.broadcast_to(np.eye(4), (len(t), 4, 4)).copy()
    wrist[:, :3, 3] = np.column_stack((t, 3*t, -2*t))
    edge = cutting_edge(p, wrist, np.zeros((len(t), 3)), t, np.zeros(3), np.array([0, 1., 0]), .86)
    assert abs(edge @ [1, 0, -2]) == pytest.approx(np.sqrt(5))
    assert edge[1] == pytest.approx(0)


def test_pitch_optimizer_changes_only_one_value_and_rejects_infeasible_goal(monkeypatch, tmp_path):
    p = parse(SOURCE)
    beat = next(b for b in resolve_beats(p)["slash"] if b.name == "cut")

    def fake(candidate, folder):
        edit = next(b for b in resolve_beats(candidate)["slash"] if b.name == "cut")
        return {"beats": [{"phase": edit.phase, "name": edit.name, "observed": {"aim": edit.aim}}],
                "reasons": ["unsafe"] if edit.aim[2] > .85 else []}

    monkeypatch.setattr("text2model_forge.asset_language.weapon_tuning.rehearse", fake)
    child, report = fit_pitch(p, tmp_path, "slash", "cut", 39)
    tuning = report["tuning"]
    assert tuning["error_deg"] <= .25
    assert apply(p, parse_patch(json.dumps(tuning["patch"]))) == child
    revised = child.motion.beats[0]
    assert revised.aim[2] > beat.aim[2]
    assert revised.model_copy(update={"aim": beat.aim}) == beat
    assert child.phases == p.phases and child.parts == p.parts
    with pytest.raises(ValueError, match="no rehearsal"):
        fit_pitch(p, tmp_path, "slash", "cut", 48)
    with pytest.raises(ValueError, match="interior"):
        fit_pitch(p, tmp_path, "slash", "start", 20)
