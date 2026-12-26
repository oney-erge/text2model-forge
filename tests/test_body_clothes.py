"""A body made on its own is told what it wears, and a carried weapon is not a second object (19 December: the dwarf's
body came without clothes, and the finished file failed for "a second, detached axe" that was in its hand)."""
from __future__ import annotations

from types import SimpleNamespace

from text2model_forge.requirements import EMPTY_HANDS, Requirement, body_words, worn
from text2model_forge.studio_pipeline import empty_handed
from text2model_forge.studio_requirements import _with_carried

DWARF = "A stocky dwarf warrior with a long braided beard, a horned helmet and a two-handed axe, whole body visible."


def test_a_figure_whose_words_name_no_clothes_is_told_it_is_dressed() -> None:
    assert worn(DWARF, ["metal armor", "wooden axe", "braided hair"]) == "fully dressed in metal armor"
    assert worn(DWARF, ["wooden axe"]) == "fully dressed in clothes that suit them"
    for words in ("A knight in plate armour.", "A wizard in a long blue robe.", "A bare-chested barbarian.",
                  "A clockwork robot with a brass head.", "A skeleton warrior."):
        assert worn(words, ["metal armor"]) == "", words
    words = body_words(DWARF, ["axe"], wears=worn(DWARF, ["metal armor"]))
    assert "axe" not in words and f"fully dressed in metal armor, {EMPTY_HANDS}." in words


def test_the_body_spec_dresses_bipeds_only() -> None:
    class Spec(SimpleNamespace):
        def model_copy(self, *, update):
            return Spec(**{**self.__dict__, **update})

    axe = SimpleNamespace(category="weapon", equipment_id="two_handed_axe", description="An axe.")
    base = dict(description=DWARF, equipment=[axe], materials=["metal armor"], silhouette=["dwarf"],
                locked_features=["beard"], gameplay_readability=["whole body visible"])
    for family, dressed in (("short_biped", True), ("humanoid", True), ("quadruped", False), ("custom", False)):
        body = empty_handed(Spec(anatomy_family=family, **base))
        assert ("fully dressed" in body.description) is dressed, family


def test_the_one_object_check_of_the_finished_file_knows_what_the_character_carries() -> None:
    def row(kind: str, subject: str, apart: bool = False) -> Requirement:
        return Requirement(id=f"req_{kind}_{subject}", kind=kind, subject=subject, text=f"{kind} {subject}", severity="major",
                           origin="system", made_apart=apart)

    single, axe, beard = row("single", "object"), row("part", "axe", True), row("part", "beard")
    asked = _with_carried(single, [single, axe, beard])
    assert "axe" in asked.text and "part of it" in asked.text and "beard" not in asked.text and asked.id == single.id
    assert _with_carried(single, [single, beard]) is single                 # nothing made apart: the question as before
    assert _with_carried(beard, [single, axe, beard]) is beard


def test_the_finished_file_is_judged_with_that_wording_and_earlier_stages_are_not(tmp_path) -> None:
    from text2model_forge.studio_requirements import RequirementsMixin

    def row(kind: str, subject: str, apart: bool = False) -> Requirement:
        return Requirement(id=f"req_{kind}_{subject}", kind=kind, subject=subject, text=f"{kind} {subject}", severity="major",
                           origin="system", made_apart=apart)

    asked: dict[str, list[str]] = {}

    def judge(items, views, context):
        asked[context.stage_id] = [item.text for item in items]
        return []

    studio = SimpleNamespace(_known_from_measures=lambda *a: {}, _noun=lambda run: "dwarf", _is_posed=lambda run: True)
    run = SimpleNamespace(requirements=[row("single", "object"), row("part", "axe", True)],
                          spec=SimpleNamespace(asset_kind="character"))
    for stage in ("D1", "D10"):
        RequirementsMixin._judge_requirements(studio, run, SimpleNamespace(judge_requirements=judge), stage, {}, tmp_path)
    assert asked["D1"] == ["single object"]                       # the concept shows the body alone: the plain question
    assert any("part of it" in text for text in asked["D10"])


def test_the_drawing_prompt_of_a_body_made_apart_says_what_it_wears() -> None:
    # The unit tests above passed while the prompt sent to the image model still named no clothes: a second path writes it.
    from text2model_forge.studio_requirements import composed_concept_plan

    def run(family: str, carried: str) -> SimpleNamespace:
        stage = SimpleNamespace(metrics={"carried": carried})
        return SimpleNamespace(description=DWARF, must_have_features="", requirements=[], stage=lambda _: stage,
                               spec=SimpleNamespace(anatomy_family=family, materials=["metal armor"], equipment=[],
                                                    asset_kind="character", title="Dwarf", behavior="deformable_animated",
                                                    description=DWARF))

    drawing = SimpleNamespace(requirement_results=[], iteration=1, evidence=[])
    prompt = composed_concept_plan(run("short_biped", "axe"), drawing).positive_prompt
    assert f"fully dressed in metal armor, {EMPTY_HANDS}" in prompt and "axe" not in prompt
    assert "fully dressed" not in composed_concept_plan(run("quadruped", "axe"), drawing).positive_prompt
    assert "fully dressed" not in composed_concept_plan(run("short_biped", ""), drawing).positive_prompt     # not apart


def test_a_body_told_what_to_wear_has_its_drawing_checked_for_clothes(tmp_path) -> None:
    from text2model_forge.requirements import drawn_dressed
    from text2model_forge.studio_requirements import RequirementsMixin

    spec = SimpleNamespace(anatomy_family="short_biped", materials=["metal armor"], equipment=[], asset_kind="character",
                           title="Dwarf")
    (check,) = drawn_dressed(DWARF, spec)
    assert check.applies_to("D1") and not check.applies_to("D2") and not check.applies_to("D10")
    assert drawn_dressed("A knight in plate armour.", spec) == []
    assert drawn_dressed(DWARF, SimpleNamespace(anatomy_family="quadruped", materials=[])) == []

    asked: list = []
    run = SimpleNamespace(description=DWARF, must_have_features=None, spec=spec, run_id="r", requirements=[], repairs=[])

    class Stop(Exception):
        pass

    def keep(*args, **kwargs):
        asked.extend(run.requirements)
        raise Stop

    for apart in (True, False):
        asked.clear()
        studio = SimpleNamespace(_is_posed=lambda _: True, _equipment_apart=lambda _, apart=apart: apart,
                                 _requirement_brief=lambda r: r.description, store=SimpleNamespace(run_root=keep))
        try:
            RequirementsMixin._extract_requirements(studio, run, SimpleNamespace(extract_requirements=lambda *a, **k: []))
        except Stop:
            pass
        assert ("req_part_clothing" in {item.id for item in asked}) is apart


def test_the_words_the_model_is_sent_say_the_carried_weapon_belongs_to_the_character() -> None:
    # The check above passed while the model was never told: the question is written from the subject, not the text.
    from text2model_forge.requirement_judge import question_for

    def row(kind: str, subject: str, apart: bool = False) -> Requirement:
        return Requirement(id=f"req_{kind}_{subject}", kind=kind, subject=subject, text=f"{kind} {subject}", severity="major",
                           origin="system", made_apart=apart)

    single = row("single", "object")
    plain, _ = question_for(single, figure=True)
    carried, _ = question_for(_with_carried(single, [single, row("part", "axe", True), row("part", "shield", True)]),
                              figure=True)
    assert "only one object" in plain and "belongs to it" not in plain
    assert "only one character" in carried and "The axe and shield it holds or carries belongs to it" in carried
