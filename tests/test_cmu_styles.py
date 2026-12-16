"""CMU's own words for how a person moves (``learn.curation.cmu_styles``, data plan 15)."""
from __future__ import annotations

from text2model_forge.learn.curation.cmu_styles import describe


def _row(action, original, caption, *, source="cmu-mocap", style="neutral"):
    return {"source_id": source, "family": "humanoid", "action": action, "style": style,
            "text": {"caption_original": original, "caption_canonical": caption}}


def test_reaching_on_tiptoe_is_a_reach_not_a_sneaky_jump():
    row = describe(_row("jump", "jump up to grab, reach for, tiptoe", "A person jumps sneakily.", style="sneaky"))
    assert row["text"]["caption_canonical"] == "A person jumps up, reaching for something overhead." and row["style"] == "neutral"


def test_a_styled_walk_says_its_style():
    row = describe(_row("walk_forward", "Walk With Arms Out, balancing", "A person walks forward."))
    assert row["text"]["caption_canonical"].endswith("with the arms held out to the sides, balancing.")


def test_two_person_takes_leave():
    assert describe(_row("walk_forward", "walk with partner (2 subjects - subject B)", "A person walks forward.")) is None


def test_other_sources_pass_unchanged():
    row = _row("walk_forward", "Walk With Arms Out, balancing", "A person walks forward.", source="100style")
    assert describe(row) is row
