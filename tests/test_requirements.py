"""The user's requirements: how D0 types them, and how the judge's answers are turned into verdicts."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from text2model_forge import repair
from text2model_forge.requirement_judge import (
    BoxesAnswer,
    ColorAnswer,
    InventoryAnswer,
    JudgeContext,
    MaterialAnswer,
    PlacementAnswer,
    RequirementJudge,
    color_shares,
    decide,
    pick_views,
)
from text2model_forge.requirements import ExtractedRequirement, build_requirements, emphasis, summarize


def test_unscaled_relative_size_is_not_an_automatic_failure():
    extracted = [ExtractedRequirement(source="a small stool", kind="shape", subject="stool", value="small",
                                      count=0, side="none")]
    requirements, _ = build_requirements("a small stool", extracted, title="Stool")
    size = next(item for item in requirements if item.kind == "shape" and item.value == "small")
    assert size.verifier == "none"
    assert "scale" in size.unverifiable


def extracted(source: str, kind: str, subject: str, value: str = "", count: int = 0, side: str = "none"):
    return ExtractedRequirement(source=source, kind=kind, subject=subject, value=value, count=count, side=side)


def test_even_lighting_is_presentation_but_a_lit_lantern_is_an_asset_state():
    brief = "A warrior holding a lit lantern, evenly lit against a plain background."
    requirements, dropped = build_requirements(brief, [
        extracted("lit lantern", "state", "lantern", "lit"),
        extracted("evenly lit", "state", "warrior", "evenly lit"),
    ], figure=True, title="Warrior")
    assert any(item.subject == "lantern" and item.value == "lit" for item in requirements)
    assert not any(item.value == "evenly lit" for item in requirements)
    assert any("about the picture" in item for item in dropped)


def test_motion_clips_are_not_demanded_as_visible_parts_of_a_still_image():
    brief = "A warrior holding a sword, with idle and walk animation."
    requirements, dropped = build_requirements(brief, [
        extracted("sword", "part", "sword"),
        extracted("idle", "part", "animation"),
        extracted("walk", "style", "animation", "walk animation"),
    ], figure=True, title="Warrior", must_have="red cloak; Animation clips required: idle, walk.")
    assert any(item.subject == "sword" for item in requirements)
    assert not any(item.subject == "animation" for item in requirements)
    assert any(item.text == "red cloak" for item in requirements)
    assert not any("Animation clips required" in item.text for item in requirements)
    assert sum("motion belongs" in item for item in dropped) == 2


def test_unpainted_geometry_asks_for_the_part_without_its_color_or_material():
    from text2model_forge.requirement_judge import prompt_text

    brief = "A warrior with brown leather armor."
    requirements, _ = build_requirements(brief, [
        extracted("brown leather armor", "part", "armor", "brown leather"),
    ], figure=True, title="Warrior")
    armor = next(item for item in requirements if item.kind == "part" and item.subject == "armor")
    geometry = prompt_text(armor, JudgeContext(stage_id="D2", noun="warrior", figure=True, untextured=True), ["front"])
    painted = prompt_text(armor, JudgeContext(stage_id="D1", noun="warrior", figure=True, untextured=False), ["concept"])
    assert "is this present: armor?" in geometry
    assert "brown leather armor" not in geometry
    assert "brown leather armor" in painted


KNIGHT = ("A knight with a shield in the left hand and a closed leather satchel. Three iron bands on the shield. "
          "No helmet. Neutral studio presentation.")


def asked(requirements):
    """Without the two rows code adds to every checklist."""
    return [item for item in requirements if item.origin != "system"]


def knight_requirements():
    return build_requirements(KNIGHT, [
        extracted("A knight", "part", "knight"),
        extracted("shield in the left hand", "part", "shield", side="left"),
        extracted("shield", "part", "shield", value="kite"),
        extracted("closed leather satchel", "state", "satchel", value="closed"),
        extracted("Three iron bands", "part", "band", value="iron"),
        extracted("No helmet", "absent", "helmet"),
        extracted("golden wings", "part", "wing"),
        extracted("Neutral studio presentation", "style", "knight", value="neutral studio presentation"),
    ], figure=True, title="Armored Knight")


def test_requirements_quote_the_brief_and_keep_one_entry_per_thing() -> None:
    requirements, dropped = knight_requirements()
    by_id = {item.id: item for item in requirements}

    # A part named with a number is a count; a sided part also asks which side; duplicates collapse.
    assert by_id["req_count_band"].count == 3
    assert [item.kind for item in requirements if item.subject == "shield"] == ["placement", "part"] or sorted(
        item.kind for item in requirements if item.subject == "shield") == ["part", "placement"]
    assert by_id["req_placement_shield"].side == "left"
    assert "character's left hand" in by_id["req_placement_shield"].text
    assert by_id["req_state_satchel_closed"].text == "the satchel is closed"
    assert by_id["req_absent_helmet"].text == "there is no helmet"
    # Invented parts, the object itself and the presentation of the picture are dropped, with the reason.
    reasons = " | ".join(dropped)
    assert "golden wings" in reasons and "not in the brief" in reasons
    assert "object itself" in reasons
    assert "about the picture" in reasons
    assert not any(item.subject == "knight" for item in asked(requirements))


def test_a_must_have_the_model_missed_is_still_judged_and_is_critical() -> None:
    requirements, _ = build_requirements("A plain oak chest.", [], must_have="separate crank; a red seal", title="Chest")
    assert [(item.severity, item.text) for item in asked(requirements)] == [
        ("critical", "separate crank"), ("critical", "a red seal")]
    assert requirements[0].origin == "must_have"


def test_counts_come_from_code_even_when_the_model_returns_nothing() -> None:
    requirements, _ = build_requirements("A sturdy three-legged wooden stool.", None, title="Stool")
    assert [(item.id, item.count, item.severity) for item in asked(requirements)] == [("req_count_leg", 3, "critical")]
    assert emphasis(requirements[0])[0].startswith("Exactly three legs")


def test_every_checklist_asks_for_one_object_with_nothing_floating() -> None:
    requirements, _ = build_requirements("A sturdy three-legged wooden stool.", None, title="Stool")
    system = {item.id: item for item in requirements if item.origin == "system"}
    assert set(system) == {"req_single_object", "req_attached_object"}
    assert system["req_attached_object"].verifier == "measured"
    assert not system["req_attached_object"].applies_to("D1")
    paired, _ = build_requirements("A set of two candle holders.", None, title="Holders")
    assert "req_single_object" not in {item.id for item in paired}


def test_the_users_words_outrank_the_models_reading_and_positions_are_kept() -> None:
    requirements, notes = build_requirements(
        "A chest with a lock on the front, a stripe around the middle and a ring handle on top, holding a key in the "
        "left hand.",
        [extracted("key in the left hand", "part", "key", side="right")], title="Chest")
    sides = {item.subject: item.side for item in requirements if item.kind == "placement"}
    assert sides == {"key": "left", "lock": "front", "stripe": "middle", "handle": "top"}
    assert any(note.startswith("corrected:") and "left" in note for note in notes)


def test_a_shade_without_a_hue_is_reported_and_a_shade_with_one_stays_with_it() -> None:
    lone, _ = build_requirements("A dark anvil.", [extracted("dark", "color", "anvil", value="dark")], title="Anvil")
    shade = next(item for item in lone if item.kind == "color")
    assert shade.verifier == "none" and shade.severity == "minor"
    both, _ = build_requirements(
        "A dark grey anvil.", [extracted("dark", "color", "anvil", value="dark"),
                               extracted("grey", "color", "anvil", value="grey")], title="Anvil")
    assert [item.value for item in both if item.kind == "color"] == ["dark grey"]


def test_a_count_is_read_from_boxes_not_from_the_words(tmp_path: Path) -> None:
    """Asked how many bands a two-band chest had, the 9B read "three iron bands" back from the brief."""
    requirements, _ = build_requirements(
        "A chest with three iron bands.", [extracted("three iron bands", "part", "band", value="iron")], title="Chest")
    count = next(item for item in requirements if item.kind == "count")
    two = {"seen": "bands", "boxes": [[0, 100, 900, 200], [0, 500, 900, 600], [5, 505, 900, 600]], "confidence": 90}
    client = ScriptedJudgeClient(two, two)
    got = judge_with(client).judge([count], views(tmp_path, "front", "quarter", "top"), JudgeContext("D2", noun="chest"))
    assert got[0].result == "fail" and got[0].detail.startswith("2 boxed")
    assert [name for name, _ in client.calls] == [BoxesAnswer.__name__] * 2
    assert "three iron bands" not in client.calls[0][1]


def test_the_verdicts_read_are_those_of_the_selected_candidate() -> None:
    from types import SimpleNamespace

    from text2model_forge.requirements import RequirementResult, current_results

    def verdict(artifact, iteration, result):
        return RequirementResult(requirement_id="req_count_leg", stage_id="D1", result=result, artifact=artifact,
                                 iteration=iteration)

    stage = SimpleNamespace(
        requirement_results=[verdict("d1-i01-candidate-1", 1, "pass"), verdict("d1-i02-candidate-2", 2, "fail")],
        human_decisions=[SimpleNamespace(decision="approve", selected_evidence_id="d1-i01-candidate-1")], metrics={})
    assert [item.result for item in current_results(stage)] == ["pass"]
    stage.human_decisions = []
    assert [item.result for item in current_results(stage)] == ["fail"]


def test_the_concept_prompt_written_by_code_leads_with_what_was_missed() -> None:
    from text2model_forge.requirements import RequirementResult
    from text2model_forge.studio_models import new_studio_run
    from text2model_forge.studio_requirements import composed_concept_plan

    brief = "An original oak dining chair with an armrest, painted dark red, four tapered legs."
    run = new_studio_run("composed", brief)
    run.requirements, _ = build_requirements(brief, [extracted("an armrest", "part", "armrest")], title="Chair")
    run.stage("D1").requirement_results = [
        RequirementResult(requirement_id="req_part_armrest", stage_id="D1", result="fail", iteration=1)]
    plan = composed_concept_plan(run, run.stage("D1"))
    assert plan.positive_prompt.startswith("A large, clearly visible armrest. An original oak dining chair")
    assert brief.rstrip(".") in plan.positive_prompt and len(set(plan.seeds)) == 2
    assert "a missing armrest" in plan.negative_prompt


def test_a_painted_stripe_is_judged_only_where_there_is_paint() -> None:
    """Live: a mug's stripe was "missing" on the bare 3D shape, which cost two reconstructions and a redraw."""
    from text2model_forge.requirement_judge import prompt_text

    brief = "A white mug with a red stripe around the middle and a handle."
    requirements, dropped = build_requirements(brief, [
        extracted("a red stripe around the middle", "part", "stripe"),
        extracted("a handle", "part", "handle"),
        extracted("white mug", "color", "mug", value="white"),
        extracted("around the middle", "placement", "mug", side="middle")], title="Mug")
    by_id = {item.id: item for item in requirements}
    assert "req_placement_mug" not in by_id and any("object itself has no position" in item for item in dropped)
    for name in ("req_part_stripe", "req_placement_stripe"):
        assert [stage for stage in ("D1", "D2", "D3", "D8", "D10") if by_id[name].applies_to(stage)] == [
            "D1", "D8", "D10"], name
    assert by_id["req_part_handle"].applies_to("D2")
    prompt = prompt_text(by_id["req_color_mug_white"], JudgeContext("D10", noun="mug"), ["front"])
    assert "main color of the mug itself" in prompt and "Ignore stripes" in prompt


def test_what_the_user_rules_out_gets_no_position_and_an_unknowable_back_is_not_repaired() -> None:
    """Live: "no back panel" also asked for a panel on the back, and a teapot's "back" was routed to a redraw."""
    shelf, _ = build_requirements("A pine bookshelf with four shelves and no back panel.", [], title="Bookshelf")
    assert [item.id for item in shelf if item.kind in {"part", "placement", "absent"}] == ["req_absent_back_panel"]
    teapot, _ = build_requirements("A teapot with a handle on the back.", [], title="Teapot")
    back = next(item for item in teapot if item.kind == "placement")
    assert back.verifier == "none" and "back" in back.unverifiable
    figure, _ = build_requirements("A knight with a cape on the back.", [], figure=True, title="Knight")
    assert next(item for item in figure if item.kind == "placement").verifier == "judge"


def test_a_part_named_with_its_material_is_also_checked_for_that_material() -> None:
    """A purple plastic stopper passed "has a cork stopper": nothing asked whether it was cork."""
    requirements, _ = build_requirements(
        "A potion bottle with a cork stopper.", [extracted("a cork stopper", "part", "stopper", value="cork")],
        title="Potion")
    assert "req_material_stopper_cork" in {item.id for item in requirements}


def test_an_objects_part_is_placed_from_boxes_alone() -> None:
    from text2model_forge.requirement_judge import ObjectPlacementAnswer, question_for

    requirements, _ = build_requirements("A mug with a stripe around the middle.", [], title="Mug")
    middle = next(item for item in requirements if item.kind == "placement")
    question, schema = question_for(middle)
    assert schema is ObjectPlacementAnswer and "head_shows" not in question

    def answer(top: int, bottom: int) -> ObjectPlacementAnswer:
        return ObjectPlacementAnswer(seen="mug", item_visible=True, item_box=[200, top, 800, bottom],
                                     reference_box=[200, 200, 800, 800], confidence=90)

    assert decide(middle, answer(450, 550), figure=False)[0] == "pass"
    assert decide(middle, answer(220, 260), figure=False)[0] == "fail"  # lines at the rim
    assert decide(middle, answer(0, 0), figure=False)[0] == "unknown"  # empty box


def test_a_stripe_with_almost_none_of_its_color_is_not_there(tmp_path: Path) -> None:
    """Faint red scratches on a mug passed "has a stripe", "the stripe is red" and "around the middle"."""
    from text2model_forge.requirement_judge import missing_paint

    brief = "A white mug with a red stripe around the middle."
    requirements, _ = build_requirements(brief, [
        extracted("a red stripe", "part", "stripe"), extracted("red stripe", "color", "stripe", value="red"),
        extracted("white mug", "color", "mug", value="white")], title="Mug")

    def picture(height: int) -> dict[str, Path]:
        image = Image.new("RGB", (200, 200), (30, 30, 30))
        image.paste((240, 240, 240), (50, 50, 150, 150))
        image.paste((200, 20, 20), (50, 95, 150, 95 + height))
        image.save(tmp_path / f"front_{height}.png")
        return {"front": tmp_path / f"front_{height}.png"}

    scratches = missing_paint(requirements, picture(2))
    assert scratches["req_part_stripe"][0] == "fail" and scratches["req_color_stripe_red"][0] == "fail"
    assert scratches["req_placement_stripe"][0] == "unknown"
    assert missing_paint(requirements, picture(25)) == {}
    # Vertical red lines, which a repaint produced, are red enough but run around nothing.
    lines = Image.new("RGB", (200, 200), (30, 30, 30))
    lines.paste((240, 240, 240), (50, 50, 150, 150))
    for x in range(55, 150, 15):
        lines.paste((200, 20, 20), (x, 50, x + 3, 150))
    lines.save(tmp_path / "lines.png")
    verdicts = missing_paint(requirements, {"front": tmp_path / "lines.png"})
    assert set(verdicts) == {"req_placement_stripe"} and verdicts["req_placement_stripe"][0] == "fail"


def test_a_purple_stopper_is_not_cork(tmp_path: Path) -> None:
    requirements, _ = build_requirements(
        "A potion bottle with a cork stopper.", [extracted("a cork stopper", "part", "stopper", value="cork")],
        title="Potion")
    cork = next(item for item in requirements if item.kind == "material")
    Image.new("RGB", (100, 100), (120, 60, 160)).save(tmp_path / "front.png")
    locate = {"seen": "stopper", "visible": True, "box": [200, 200, 800, 800]}
    client = ScriptedJudgeClient(locate)
    got = judge_with(client).judge([cork], {"front": tmp_path / "front.png"}, JudgeContext("D10", noun="bottle"),
                                   tmp_path / "crops")
    assert got[0].result == "fail" and got[0].method == "measured" and "tan or brown" in got[0].detail
    assert len(client.calls) == 1  # only to find the stopper


def test_a_floating_piece_fails_only_the_item_held_on_that_side() -> None:
    """A lantern floating below a statue's right hand also failed the shield in its left."""
    from types import SimpleNamespace

    from text2model_forge.studio_requirements import RequirementsMixin

    brief = "A knight holding a lantern in the right hand and a shield in the left hand."
    requirements, _ = build_requirements(brief, [
        extracted("a lantern in the right hand", "part", "lantern", side="right"),
        extracted("a shield in the left hand", "part", "shield", side="left")], figure=True, title="Knight")
    run = SimpleNamespace(requirements=requirements, description=brief)
    values = SimpleNamespace(largest_floating_share=0.03, floating_offset=-0.27, separate_objects=0, base_roundness=None)
    known = RequirementsMixin._known_from_measures(SimpleNamespace(_is_posed=lambda _: True), run, "D10", values)

    assert known["req_placement_lantern"].result == "fail"
    assert "req_placement_shield" not in known
    assert known["req_attached_object"].result == "fail"


def test_a_part_is_asked_with_the_users_words_for_it_and_nothing_else_of_the_brief() -> None:
    from text2model_forge.requirement_judge import prompt_text

    brief = "A tall wooden crate with visible nail heads, painted dark red."
    requirements, _ = build_requirements(brief, [extracted("visible nail heads", "part", "nail head")], title="Crate")
    part = next(item for item in requirements if item.kind == "part")
    prompt = prompt_text(part, JudgeContext("D10", noun="crate"), ["front"])
    assert 'words for this part: "visible nail heads"' in prompt and "dark red" not in prompt
    sided, _ = build_requirements("A knight with a shield in the left hand.",
                                  [extracted("a shield in the left hand", "part", "shield", side="left")], title="Knight")
    shield = next(item for item in sided if item.kind == "part")
    assert 'words for this part: "a shield".' in prompt_text(shield, JudgeContext("D10", noun="knight"), ["front"])


def test_two_ineffective_repairs_end_the_repairs_for_that_check() -> None:
    from text2model_forge.studio_models import new_studio_run
    from text2model_forge.studio_requirements import exhausted_targets, note_repair, verify_repairs

    run = new_studio_run("ledger", "A three-legged stool.")
    note_repair(run, target="req_count_leg", stage_id="D2", operation="geometry.reseed", iteration=1)
    assert verify_repairs(run, "D2", {"req_count_leg": "fail"}, 1) == []  # the failed attempt does not verify itself
    verify_repairs(run, "D2", {"req_count_leg": "fail"}, 2)
    assert exhausted_targets(run) == set()
    note_repair(run, target="req_count_leg", stage_id="D2", operation="route.concept", iteration=2)
    verify_repairs(run, "D2", {"req_count_leg": "unknown"}, 3)
    assert [item.outcome for item in run.repairs] == ["not_fixed", "inconclusive"]
    assert exhausted_targets(run) == {"req_count_leg"}


def _placement(side_of_item: int, head: str = "face") -> PlacementAnswer:
    return PlacementAnswer(seen="a goblin", head_shows=head, reference_box=[400, 100, 600, 300], item_visible=True,
                           item_box=[side_of_item - 50, 300, side_of_item + 50, 600], confidence=90)


@pytest.mark.parametrize("item_x, head, result", [
    (750, "face", "pass"),  # facing us, its left hand is on the right of the picture
    (250, "face", "fail"),  # swapped: the shield is in the right hand
    (250, "back_of_head", "pass"),  # seen from behind, left is left
    (500, "face", "unknown"),  # in front of the body: not told apart
    (750, "profile", "unknown"),
])
def test_which_hand_is_read_from_the_side_of_the_picture(item_x: int, head: str, result: str) -> None:
    requirements, _ = knight_requirements()
    placement = next(item for item in requirements if item.id == "req_placement_shield")
    assert decide(placement, _placement(item_x, head), figure=True)[0] == result


def test_code_matches_colors_materials_and_absences() -> None:
    requirements, _ = build_requirements(
        "An oak chair painted dark green with no cushion.",
        [extracted("oak", "material", "chair", value="oak"), extracted("dark green", "color", "chair", value="dark green"),
         extracted("no cushion", "absent", "cushion")], title="Chair")
    by_kind = {item.kind: item for item in requirements}
    assert decide(by_kind["material"], MaterialAnswer(seen="grain", material="wood", confidence=90), figure=False)[0] == "pass"
    assert decide(by_kind["material"], MaterialAnswer(seen="shine", material="metal", confidence=90), figure=False)[0] == "fail"
    assert decide(by_kind["color"], ColorAnswer(seen="paint", color="green", confidence=90), figure=False)[0] == "pass"
    assert decide(by_kind["color"], ColorAnswer(seen="paint", color="multicolored", confidence=90), figure=False)[0] == "unknown"
    present = InventoryAnswer(parts_seen=["cushion"], where="on the seat", answer="yes", confidence=90)
    assert decide(by_kind["absent"], present, figure=False)[0] == "fail"


class ScriptedJudgeClient:
    """Returns the queued answers, each validated through the requested schema, and keeps what was asked."""

    def __init__(self, *answers) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, str]] = []

    def request(self, *, model, messages, response_model, max_attempts, temperature, max_tokens, reasoning_effort):
        content = messages[0]["content"]
        self.calls.append((response_model.__name__, content[0]["text"]))
        return response_model.model_validate(self.answers.pop(0))


def inventory(answer: str, where: str = "nowhere") -> dict:
    return {"parts_seen": ["seat"], "where": where, "answer": answer, "confidence": 90}


def views(tmp_path: Path, *names: str) -> dict[str, Path]:
    paths = {}
    for name in names:
        paths[name] = tmp_path / f"{name}.png"
        Image.new("RGB", (32, 32), (120, 80, 40)).save(paths[name])
    return paths


def judge_with(client) -> RequirementJudge:
    return RequirementJudge(model="test", client=client, image_content=lambda p: {"type": "text", "text": p.name}, workers=1)


@pytest.mark.parametrize("answers, result", [
    (["yes"], "pass"),  # a pass is accepted at once
    (["no", "no"], "fail"),  # a fail is confirmed with other pictures
    (["no", "yes"], "unknown"),  # the two looks disagree: never a pass, never a fail
    (["cant_tell", "yes"], "pass"),  # an unsure first look may be settled by the second
    (["cant_tell", "no"], "unknown"),
])
def test_a_failure_needs_two_looks(tmp_path: Path, answers: list[str], result: str) -> None:
    brief = "A tall chair with an armrest."
    requirements, _ = build_requirements(brief, [extracted("an armrest", "part", "armrest")], title="Chair")
    requirements = asked(requirements)
    client = ScriptedJudgeClient(*(inventory(a) for a in answers))
    got = judge_with(client).judge(requirements, views(tmp_path, "front", "quarter", "back", "side", "top"),
                                   JudgeContext("D2", noun="chair", untextured=True,
                                                facts=("4 supports reach the floor",)))
    assert [item.result for item in got] == [result]
    assert len(client.calls) == len(answers)
    prompt = client.calls[0][1]
    # One requirement, the kind of object, the measured numbers and the untextured warning; never the whole brief,
    # which the model reads back as if it saw it.
    assert "armrest" in prompt and "3D chair" in prompt and "tall chair" not in prompt
    assert "4 supports reach the floor" in prompt and "not the object's color" in prompt


def test_a_model_that_does_not_answer_is_unknown(tmp_path: Path) -> None:
    class Broken:
        def request(self, **_):
            raise RuntimeError("connection refused")

    requirements, _ = build_requirements("A stool with a seat.", [extracted("a seat", "part", "seat")], title="Stool")
    got = judge_with(Broken()).judge(asked(requirements), views(tmp_path, "front"), JudgeContext("D2"))
    assert got[0].result == "unknown" and "did not answer" in got[0].detail


def test_a_stage_without_pictures_does_not_pass_a_requirement() -> None:
    requirements, _ = build_requirements("A stool with a seat.", [extracted("a seat", "part", "seat")], title="Stool")
    got = judge_with(ScriptedJudgeClient()).judge(asked(requirements), {}, JudgeContext("D8"))
    assert got[0].result == "unknown" and got[0].method == "none"


def test_views_are_chosen_for_the_requirement_and_differ_on_the_second_look(tmp_path: Path) -> None:
    all_views = views(tmp_path, "front", "quarter", "side", "back", "top")
    assert [name for name, _ in pick_views("placement", all_views)] == ["front"]
    assert [name for name, _ in pick_views("state", all_views)] == ["quarter", "top", "front"]
    assert [name for name, _ in pick_views("part", all_views, confirm=True)] == ["side", "top", "quarter"]


def test_color_shares_ignore_the_background(tmp_path: Path) -> None:
    picture = Image.new("RGB", (100, 100), (20, 220, 40))
    picture.paste((200, 30, 30), (30, 30, 70, 70))
    path = tmp_path / "red.png"
    picture.save(path)
    assert color_shares(path).startswith("red 100%")


def test_requirement_failures_map_to_repairs_by_kind() -> None:
    assert [lever.operations[0] for lever in repair.levers_for("D1", "req_part_shield")] == ["concept.emphasize"]
    assert repair.levers_for("D8", "req_color_cape_blue")[0].operations[0] == "surface.recolor_part"  # reviewer, 6 Dec
    assert repair.levers_for("D1", "count_leg")[0].operations[0] == "concept.reseed"
    assert repair.levers_for("D2", "supports")[0].operations[0] == "route.concept"


def test_the_coverage_table_shows_each_requirement_at_every_stage() -> None:
    from text2model_forge.requirements import RequirementResult

    requirements, _ = build_requirements("A three-legged stool.", None, title="Stool")

    class Stage:
        def __init__(self, stage_id, state, result):
            self.stage_id, self.state = stage_id, state
            self.requirement_results = [RequirementResult(requirement_id="req_count_leg", stage_id=stage_id,
                                                          result=result)] if result else []

    table = summarize(asked(requirements), [Stage("D1", "approved", "pass"), Stage("D2", "rejected", "fail"),
                                     Stage("D3", "pending", "pass"), Stage("D10", "pending", None)])
    assert table == [{"id": "req_count_leg", "requirement": "exactly three legs", "severity": "critical",
                      "latest": "fail", "stages": {"D1": "pass", "D2": "fail"}, "detail": ""}]


# ------------------------------------------------------------------------------------- from the live chest run


def test_a_green_asset_gets_a_backdrop_it_does_not_use() -> None:
    from text2model_forge.studio_comfy import backdrop_for

    assert backdrop_for("A wooden stool with a round seat.") == "green"
    assert backdrop_for("A treasure chest painted dark green.") == "magenta"
    assert backdrop_for("A small goblin warrior with a purple cape.") == "blue"


def test_a_green_subject_survives_the_magenta_cutout(tmp_path: Path) -> None:
    """On the green screen a dark green chest lost 23 of 24 concepts: the keyer took the chest with the backdrop."""
    from text2model_forge.studio_comfy import make_chroma_alpha

    picture = Image.new("RGB", (128, 128), (235, 20, 230))
    picture.paste((20, 90, 40), (32, 32, 96, 96))
    source, out = tmp_path / "chest.png", tmp_path / "cut.png"
    picture.save(source)
    make_chroma_alpha(source, out, key="magenta")
    with Image.open(out) as cut:
        assert cut.getpixel((64, 64))[3] == 255 and cut.getpixel((2, 2))[3] == 0


def test_the_prompt_names_the_backdrop_the_cutout_expects() -> None:
    from text2model_forge.studio_pipeline import _geometry_ready_backdrop_guard

    positive, negative = _geometry_ready_backdrop_guard(
        "A dark green chest on a flat pure green background (#00ff00).", "green clothing, blurry", "magenta")
    assert "dark green chest" in positive and "magenta background" in positive and "#00ff00" not in positive
    assert "green" not in negative and "magenta reflections" in negative


def test_the_base_coat_takes_the_color_of_the_whole_object() -> None:
    from text2model_forge.requirements import base_color_for, object_noun

    brief = "A wooden treasure chest with a closed lid, a golden lock and no gems, painted dark green."
    requirements, dropped = build_requirements(brief, [
        extracted("treasure chest", "part", "chest"),
        extracted("golden lock", "part", "lock"),
        extracted("golden", "color", "lock", value="gold"),
        extracted("painted dark green", "color", "chest", value="dark green"),
    ], title="The Emerald Iron Vault")
    assert object_noun(brief) == "chest"
    assert not any(item.id == "req_part_chest" for item in requirements), dropped
    assert base_color_for(requirements, brief) == "dark green"
    assert base_color_for([item for item in requirements if item.subject == "lock"], brief) == ""


def test_the_base_coat_uses_the_requested_color(monkeypatch) -> None:
    import runpy
    import sys
    import types

    monkeypatch.setitem(sys.modules, "bpy", types.ModuleType("bpy"))
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "resources/adapters/prepare_semantic_surface_baseline.py"))
    dark, light = script["requested_base"]("dark green")
    assert light[1] > light[0] and light[1] > light[2] and light[1] < script["requested_base"]("green")[1][1]
    assert script["requested_base"]("chartreuse") is None


def test_the_image_prompt_never_names_what_must_be_absent() -> None:
    """The concept generator ignores the negative prompt, so "No helmet" drew a helmet eight times."""
    from text2model_forge.requirements import without_negations

    prompt = without_negations("A stone knight statue on a square plinth. No helmet. Render the stone.", ["helmet"])
    assert prompt == "Bare head with the face and hair fully visible. A stone knight statue on a square plinth. Render the stone."
    assert without_negations("A chest with a closed lid and no gems, painted green.", ["gem"]) == (
        "A chest with a closed lid, painted green.")


def test_a_style_that_only_names_the_object_is_not_a_requirement() -> None:
    requirements, dropped = build_requirements(
        "A stone knight statue holding a lantern, stylized game art.",
        [extracted("knight statue", "style", "statue", value="knight"),
         extracted("stylized game art", "style", "statue", value="stylized")], title="Sentinel")
    assert [item.value for item in requirements if item.kind == "style"] == ["stylized"]
    assert "names the object" in dropped[0]


def test_cleanup_that_barely_changed_the_shape_keeps_what_3d_saw(tmp_path: Path) -> None:
    import json

    from text2model_forge.requirements import RequirementResult
    from text2model_forge.studio_models import new_studio_run
    from text2model_forge.studio_pipeline import StudioCoordinator

    brief = "A three-legged stool with a round seat."
    run = new_studio_run("settle", brief)
    run.requirements, _ = build_requirements(
        brief, [extracted("round seat", "shape", "seat", value="round")], title="Stool")
    run.stage("D2").requirement_results = [
        RequirementResult(requirement_id=name, stage_id="D2", result="pass")
        for name in ("req_count_leg", "req_shape_seat_round")]
    (tmp_path / "blender").mkdir()
    report = tmp_path / "blender" / "comparison_report.json"
    for changed, reused in ((0.004, True), (0.006, False)):
        report.write_text(json.dumps({"maximum_material_change_fraction": changed}), encoding="utf-8")
        seen = StudioCoordinator._seen_on_this_shape(run, tmp_path)
        assert ("req_shape_seat_round" in seen) is reused
        assert "req_count_leg" not in seen  # a lost leg changes few pixels: counts are always looked at again
        if reused:
            assert seen["req_shape_seat_round"].stage_id == "D3" and seen["req_shape_seat_round"].method == "check"


def test_surface_wear_never_blocks_a_candidate() -> None:
    """"Worn" judged as a blocking state rejected the two stool concepts whose legs did not hide each other."""
    requirements, _ = build_requirements(
        "A stool with a round worn seat and a closed drawer.",
        [extracted("worn", "state", "seat", value="worn"), extracted("closed drawer", "state", "drawer", value="closed")],
        title="Stool")
    by_subject = {item.subject: item for item in requirements}
    assert by_subject["seat"].kind == "style" and by_subject["seat"].severity == "minor"
    assert not by_subject["seat"].applies_to("D2")
    assert by_subject["drawer"].kind == "state" and by_subject["drawer"].severity == "major"


def test_a_dwarf_with_a_two_handed_axe_is_not_asked_for_two_axes_a_walk_style_or_an_a_pose():
    """Live W6b, 16 December: this checklist sent a finished, moving dwarf back to its concept ("only one axe is present",
    "the asset is static, not an animation") and judged "relaxed A-pose" on a character that walks."""
    brief = ("A stocky dwarf warrior with a long braided beard, a horned helmet and a two-handed axe, standing upright in a "
             "relaxed A-pose with arms out from the body, whole body visible.")
    requirements, dropped = build_requirements(brief, [
        extracted("long braided beard", "part", "beard", "long braided"),
        extracted("horned helmet", "part", "helmet", "horned"),
        ExtractedRequirement(source="two-handed axe", kind="count", subject="axe", value="two-handed", count=2, side="none"),
        extracted("standing upright", "part", "creature"),
        extracted("Animation clips required: idle", "style", "creature", "idle animation"),
        extracted("walk", "style", "creature", "walk animation"),
        extracted("standing upright", "style", "creature", "upright creature"),
        extracted("relaxed A-pose", "style", "creature", "relaxed a-pose creature"),
        extracted("whole body visible", "style", "creature", "whole body visible creature"),
    ], figure=True, title="Dwarf Warrior", must_have="Animation clips required: idle, walk.")
    kept = {(item.kind, item.subject) for item in requirements if item.origin != "system"}
    assert kept == {("part", "beard"), ("part", "helmet"), ("part", "axe")}
    assert not any(item.kind == "count" for item in requirements)
    assert sum("motion belongs" in item for item in dropped) == 2 and sum("about the picture" in item for item in dropped) == 4
    assert any("describes the axe" in item for item in dropped)


def test_a_number_joined_to_another_word_counts_nothing_and_a_legged_stool_still_counts_legs():
    from text2model_forge.asset_judge import requested_counts

    assert requested_counts("a three-legged stool") == {"leg": 3}
    assert requested_counts("a two-handed blade") == {}
    assert requested_counts("a knight with two blades and a four-wheeled cart") == {"blade": 2, "wheel": 4}
    assert requested_counts("a two-bladed axe") == {"blade": 2}


def test_a_garment_is_judged_where_its_surface_shows_and_a_quality_is_not_a_part():
    """Live, 17 December: 'has a red robe' asked on the bare grey shape sent a mage's good mesh back to its concept, and
    'realistic proportions' became the part 'has a proportion'."""
    brief = "A woman mage in a long red robe with short dark hair, realistic proportions, holding a wooden staff."
    requirements, dropped = build_requirements(brief, [
        extracted("long red robe", "part", "robe", "red"),
        extracted("short dark hair", "part", "hair", "dark"),
        extracted("wooden staff", "part", "staff", "wooden"),
        extracted("realistic proportions", "part", "proportion"),
        extracted("realistic proportions", "style", "proportion", "realistic"),
    ], figure=True, title="Mage")
    by = {item.subject: item for item in requirements if item.kind == "part"}       # the staff also has a material row
    assert "proportion" not in by
    assert any("a quality of the whole" in item for item in dropped)
    for worn in ("robe", "hair"):
        assert [stage for stage in ("D1", "D2", "D3", "D8", "D10") if by[worn].applies_to(stage)] == ["D1", "D8", "D10"]
    elf, _ = build_requirements("A slender elf ranger in a green hooded cloak and leather armour, with a horned helmet.", [
        extracted("leather armour", "part", "leather armour"), extracted("horned helmet", "part", "helmet", "horned")], figure=True, title="Elf")
    stages = {item.subject: [s for s in ("D2", "D3", "D8") if item.applies_to(s)] for item in elf if item.kind == "part"}
    assert stages["leather armour"] == ["D8"] and stages["helmet"] == ["D2", "D3"]            # a helmet has a silhouette
    assert [stage for stage in ("D1", "D2", "D3", "D8", "D10") if by["staff"].applies_to(stage)] == ["D1", "D2", "D3", "D10"]   # a held thing has a shape


def test_what_a_character_is_does_not_become_what_it_is_made_of():
    """Live, 18 December: 'A tall human knight in plate armour' gave 'the character is made of human'; the paint stage
    failed it twice and shipped the knight with the check unmet. Plate is a material and stays."""
    brief = "A tall human knight in plate armour holding a longsword."
    requirements, dropped = build_requirements(brief, [
        extracted("human knight", "material", "character", "human"),
        extracted("plate armour", "material", "armour", "steel"),
        extracted("longsword", "part", "longsword"),
    ], figure=True, title="Knight")
    materials = {item.value for item in requirements if item.kind == "material"}
    assert "human" not in materials and "steel" in materials
    assert any("a kind of being, not a material" in item for item in dropped)


def test_empty_hands_are_the_pose_and_bare_arms_are_uncovered_not_missing():
    """Live, 19 December: a barbarian 'with bare arms ... empty hands' got 'the barbarian is empty' and 'absent arm'; the
    final review sent him back to his concept twice because the asset has arms, and he took 20 minutes."""
    brief = "A muscular barbarian with bare arms, fur boots and a leather belt, empty hands, standing upright."
    requirements, dropped = build_requirements(brief, [
        extracted("bare arms", "absent", "arm"),
        extracted("fur boots", "part", "boot", "fur"),
    ], figure=True, title="Barbarian")
    kinds = {(item.kind, item.subject, item.value) for item in requirements}
    assert not any(item.kind == "absent" and item.subject == "arm" for item in requirements)
    assert any(kind in {"state", "style"} and subject == "arm" and "bare" in value for kind, subject, value in kinds)
    assert not any(item.value == "empty" for item in requirements)
    assert any("uncovered, not missing" in note for note in dropped)
    empty, _ = build_requirements("An empty wooden crate with a lid.", [], figure=False, title="Crate")
    assert any(item.value == "empty" for item in empty)                 # an empty crate is still empty


def test_every_figure_is_checked_for_a_head_and_an_object_is_not() -> None:
    """The barbarian of the third exam pass had no head; the judge approved his concept and he was delivered."""
    from text2model_forge.requirements import build_requirements

    figure, _ = build_requirements("A barbarian with a long beard.", [], figure=True)
    head = next(item for item in figure if item.subject == "head")
    assert head.origin == "system" and head.kind == "part" and head.applies_to("D1") and head.applies_to("D10")
    barrel, _ = build_requirements("A wooden barrel with three iron bands.", [], figure=False)
    assert not any(item.subject == "head" for item in barrel)
