"""A body whose weapons and shields are made on their own is described, drawn and painted without them."""
from __future__ import annotations

import pytest

from text2model_forge.requirements import (EMPTY_HANDS, body_words, carried_nouns, drawn_without, names_carried,
                                           without_carried)
from text2model_forge.studio_models import StudioCharacterSpec, StudioEquipment

KNIGHT = ("A human knight in plate armour holding a longsword in the right hand and a round shield on the left arm, "
          "realistic proportions, standing upright in a relaxed A-pose with arms out from the body, whole body visible.")


@pytest.mark.parametrize("text, nouns, expected", [
    (KNIGHT, ["longsword", "sword", "shield"],
     "A human knight in plate armour, realistic proportions, standing upright in a relaxed A-pose with arms out from the "
     "body, whole body visible."),
    ("A slender elf ranger in a green hooded cloak holding a wooden bow in the left hand, whole body visible.", ["bow"],
     "A slender elf ranger in a green hooded cloak, whole body visible."),
    ("A stocky dwarf warrior with a long braided beard, a horned helmet and a two-handed axe, standing upright.", ["axe"],
     "A stocky dwarf warrior with a long braided beard, a horned helmet, standing upright."),
    ("An old wizard with a long white beard, a blue robe and pointed hat, leaning on a tall wooden staff.", ["staff"],
     "An old wizard with a long white beard, a blue robe and pointed hat."),
    ("A skeleton warrior with a rusty sword and a round wooden shield, glowing eyes.", ["sword", "shield"],
     "A skeleton warrior, glowing eyes."),
    # What describes the dropped thing goes with it; what the character also does stays.
    ("A knight holding a sword with a red gem and wearing a blue cape.", ["sword"], "A knight wearing a blue cape."),
    ("A barbarian with a long beard and a sword and a horned helmet.", ["sword"],
     "A barbarian with a long beard and a horned helmet."),
    # The opening phrase is the character: it only loses the word.
    ("A sword-wielding knight in armour with spiked elbow guards.", ["sword"], "A knight in armour with spiked elbow guards."),
    ("An archer with elbow pads and a longbow, a quiver on the back.", ["longbow", "bow"],
     "An archer with elbow pads, a quiver on the back."),
    ("A farmer in overalls and a straw hat.", ["sword"], "A farmer in overalls and a straw hat."),
    ("A farmer in overalls and a straw hat.", [], "A farmer in overalls and a straw hat."),
])
def test_a_description_loses_what_is_carried_and_keeps_the_rest(text, nouns, expected) -> None:
    """The first knight made with props apart was drawn holding a sword: the picture's prompt was the user's sentence,
    "holding a longsword ... and a round shield", with a request for empty hands added (19 December)."""
    out = without_carried(text, nouns)
    assert out == expected
    assert not names_carried(out, nouns)


def _knight() -> StudioCharacterSpec:
    return StudioCharacterSpec(
        asset_id="knight", title="Knight", description=KNIGHT, creative_direction="Plain.", anatomy_family="humanoid",
        height_m=1.8, silhouette=["knight", "sword", "shield"], materials=["metal", "leather"],
        equipment=[
            StudioEquipment(equipment_id="longsword", category="weapon", description="A longsword held in the right hand.",
                            socket="hand_right.grip", side="right", grip="palm_and_fingers", rigid=True),
            StudioEquipment(equipment_id="round_shield", category="shield", side="left", socket="forearm_left.shield",
                            description="A round shield strapped to the left arm (forearm), not the hand.",
                            grip="forearm_strap", rigid=True),
        ],
        locked_features=["plate armour", "longsword", "round shield"], gameplay_readability=["clear silhouette", "visible weapon"],
        negative_constraints=["no copied characters"], animations=["idle", "walk"],
    )


def test_the_carried_things_are_named_from_the_spec_and_the_body_is_checked_for_them() -> None:
    spec = _knight()
    assert carried_nouns(spec) == ["longsword", "shield", "sword"]
    words = body_words(spec.description, carried_nouns(spec))
    assert words.endswith(", " + EMPTY_HANDS + ".") and not names_carried(words, [*carried_nouns(spec), "weapon"])
    assert "weapon" not in EMPTY_HANDS and "shield" not in EMPTY_HANDS        # a model draws what it reads
    checks = drawn_without(spec)
    assert [(item.kind, item.subject) for item in checks] == [("absent", "sword"), ("absent", "shield")]
    for item in checks:
        assert item.body_only and item.applies_to("D1") and not item.applies_to("D10") and not item.applies_to("D9")


def test_the_body_spec_names_no_carried_thing_anywhere_the_painter_reads() -> None:
    from text2model_forge.studio_pipeline import empty_handed, painted_spec

    spec = _knight()
    body = empty_handed(spec)
    nouns = [*carried_nouns(spec), "weapon"]
    assert not body.equipment and body.silhouette == ["knight"] and body.locked_features == ["plate armour"]
    assert body.gameplay_readability == ["clear silhouette"]
    assert not names_carried(body.description, nouns)
    value = painted_spec(spec.model_dump(mode="json"), body)
    read = " ".join([value["description"], *value["locked_features"], *value["silhouette"],
                     *(item["description"] for item in value["equipment"])])
    assert not names_carried(read, nouns) and value["materials"] == ["metal", "leather"]
    # A list the contract wants non-empty keeps its entries when all of them are about carried things.
    only = spec.model_copy(update={"silhouette": ["sword", "shield"]})
    assert empty_handed(only).silhouette == ["sword", "shield"]


@pytest.mark.parametrize("text, expected", [
    ("Animation clips required: idle, walk.", ""),
    ("A dwarf.\n\nMust-have features: Animation clips required: idle, walk.", "A dwarf."),
    ("Must-have features: Animation clips required: idle, walk., Grounded and calm.", "Must-have features: Grounded and calm."),
    ("A red cloak. Animation clips required: idle.", "A red cloak."),
    ("A red cloak.", "A red cloak."),
])
def test_the_animation_list_never_reaches_a_picture_or_paint_prompt(text, expected) -> None:
    """The animation words reached the concept and paint prompts, which draw what they read (19 December)."""
    from text2model_forge.requirements import without_animation_words

    assert without_animation_words(text) == expected


def test_both_prompts_use_the_same_cleaning() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src/text2model_forge"
    assert 'must_have = without_animation_words(run.must_have_features or "")' in (root / "studio_requirements.py").read_text(encoding="utf-8")
    assert "spec_value[field] = without_animation_words(spec_value[field]) or spec_value[field]" in (root / "studio_pipeline.py").read_text(encoding="utf-8")
