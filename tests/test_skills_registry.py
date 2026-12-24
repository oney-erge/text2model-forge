"""Repair skills (docs/plan.md N.4 item 5): typed, checked against the stage catalogs, loaded in two steps."""

import json
from pathlib import Path

import pytest

from text2model_forge import skills_registry as S


@pytest.fixture(autouse=True)
def _fresh_cache():
    S.available_skills.cache_clear()
    yield
    S.available_skills.cache_clear()


def test_packaged_skills_load_and_match_their_stage_catalog() -> None:
    skills = S.available_skills()
    assert "surface.reproject" in skills
    reproject = skills["surface.reproject"]
    assert reproject.stage == "D8" and reproject.operation == "surface.reproject"
    assert reproject.description.startswith("Adjust conservative projection")
    assert S.for_operation("D8", "surface.reproject") == reproject and S.for_operation("D2", "surface.reproject") is None


def test_the_first_look_is_names_and_descriptions_and_the_body_comes_once_chosen() -> None:
    first = S.shortlist("D8", ["surface.reproject", "surface.retexture"])
    assert first == [{"skill": "surface.reproject", "operation": "surface.reproject",
                      "description": S.available_skills()["surface.reproject"].description}]
    full = S.body("surface.reproject")
    assert not full.startswith("---") and "escalate" in full
    with pytest.raises(KeyError):
        S.body("surface.repaint")                      # retired: never loaded


def _write_skill(root: Path, name: str, stage: str, operation: str, *, md_name: str | None = None) -> None:
    folder = root / "skills" / name
    folder.mkdir(parents=True)
    (folder / "skill.toml").write_text(
        f'name = "{name}"\nstage = "{stage}"\noperation = "{operation}"\nevidence = []\ninvalidates = ["{stage}"]\n'
        'verification = "the same requirement, re-measured"\n', encoding="utf-8")
    (folder / "SKILL.md").write_text(f"---\nname: {md_name or name}\ndescription: A skill used in a test only.\n---\n\nBody.\n",
                                     encoding="utf-8")


@pytest.mark.parametrize(("stage", "operation", "md_name", "message"), [
    ("D8", "surface.recolor_everything", None, "offers no operation"),     # no stage reads it: dead
    ("D9", "surface.reproject", None, "offers no operation"),              # the wrong stage
    ("D8", "surface.reproject", "other.name", "name it alike"),            # SKILL.md disagrees with skill.toml
])
def test_a_skill_no_stage_can_apply_is_refused(tmp_path: Path, monkeypatch, stage, operation, md_name, message) -> None:
    _write_skill(tmp_path, "surface.test", stage, operation, md_name=md_name)
    monkeypatch.setattr(S, "files", lambda package: tmp_path)
    with pytest.raises(ValueError, match=message):
        S.available_skills()


def test_the_supervisor_sees_the_shortlist_and_cannot_pick_outside_the_offer() -> None:
    from text2model_forge.supervisor import choose_repair

    seen = {}

    class Client:
        def __init__(self, target: str, operation: str):
            self.choice = {"target": target, "operation": operation, "reason": "test"}

        def request(self, *, messages, response_model, **kwargs):
            seen["prompt"] = messages[0]["content"][0]["text"]
            return response_model.model_validate(self.choice)

    options = [{"for_check": "req_color_shield_blue", "operation": "surface.reproject"}]
    context = {"skills": S.shortlist("D8", ["surface.reproject"]), "findings": [{"requirement_id": "req_color_shield_blue"}]}
    assert choose_repair(Client("req_color_shield_blue", "surface.reproject"), "local", options, context, []) == (
        "req_color_shield_blue", "surface.reproject")
    facts = json.loads(seen["prompt"].split("\n", 1)[1])
    assert facts["context"]["skills"][0]["skill"] == "surface.reproject"
    assert "Re-run D8" not in seen["prompt"]          # the body is not in the first call
    # A skill or pair the supervisor was not offered fails the schema, so nothing is applied.
    assert choose_repair(Client("req_color_shield_blue", "surface.recolor_part"), "local", options, context, []) is None
    assert choose_repair(Client("req_part_shield", "surface.reproject"), "local", options, context, []) is None


def test_when_one_operation_is_left_the_optimizer_loads_its_skill_in_full(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_stage_optimizer import ScriptedClient, _card, ask, optimizer, proposal_payload

    card = {**_card("req_color_shield_blue"), "stage": "D8",
            "options": [{"operation": "surface.reproject", "for_check": "req_color_shield_blue", "cause": "paint drift",
                         "record": "no recorded outcome yet"}]}
    client = ScriptedClient(proposal_payload({"op": "surface.reproject", "flatten": "none", "edge_px": 4, "facing": 0.5},
                                             root_cause="wrong_color", target_check="req_color_shield_blue"))
    ask(optimizer(tmp_path, client), stage_id="D8", card=card, current_settings={})
    text = client.calls[0]["messages"][0]["content"][0]["text"]
    assert "CHOSEN SKILL (surface.reproject)" in text and S.body("surface.reproject") in text
