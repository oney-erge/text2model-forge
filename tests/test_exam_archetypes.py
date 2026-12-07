"""The archetype exam's prompts and scoring (resources/training/forge_motion/exam_archetypes.py), without a model."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import exam_archetypes as E  # noqa: E402
from text2model_forge.learn.curation import archetypes as A  # noqa: E402


def test_every_held_out_word_is_the_lexicons_and_no_training_word_is_examined_as_held_out() -> None:
    assert set(E.HELD_OUT) == A.held_out_words()
    used = {w for a in A.lexicon().values() for k in ("words", "words_female", "words_male") for w in a.get(k, [])}
    assert not set(E.HELD_OUT) & used
    assert all(archetype in A.lexicon() for archetype in E.HELD_OUT.values())


def test_the_exam_prompts_cover_every_section_with_words_only_captions() -> None:
    prompts = E.prompts()
    sections = {p["section"] for p in prompts}
    assert sections == {"held_out", "contrast", "invariant", "two_handed"}
    assert len([p for p in prompts if p["section"] == "held_out"]) == len(E.HELD_OUT)
    assert all(p["prompt"].endswith(".") and not any(ch.isdigit() for ch in p["prompt"]) for p in prompts)
    assert next(p for p in prompts if p.get("word") == "banshee")["prompt"] == "A banshee drifts forward."


def test_contrast_follows_the_first_archetypes_signs() -> None:
    marks = A.signs()["styles"][A.main_style("zombie")][A.group_of("walk_forward")]
    zombie = {q: (1.0 if way == "high" else -1.0) for q, way in marks.items()}
    knight = {q: 0.0 for q in marks}
    assert E.contrast_passes("zombie", zombie, knight) is True
    assert E.contrast_passes("zombie", knight, zombie) is False
    assert E.contrast_passes("warrior", zombie, knight) is None          # no 100STYLE seed, no signs


def test_invariance_allows_seed_spread_and_refuses_a_real_difference() -> None:
    a = [{"speed_h_s": 0.40}, {"speed_h_s": 0.44}, {"speed_h_s": 0.42}]
    b = [{"speed_h_s": 0.41}, {"speed_h_s": 0.45}, {"speed_h_s": 0.43}]
    c = [{"speed_h_s": 0.70}, {"speed_h_s": 0.72}, {"speed_h_s": 0.71}]
    assert E.invariant_passes(a, b) and not E.invariant_passes(a, c)


def test_a_two_handed_grip_keeps_the_hands_apart_by_the_items_length() -> None:
    t = np.linspace(0, 2 * np.pi, 60)
    left = np.stack([np.cos(t), np.sin(t), np.ones_like(t)], axis=1)
    held = left + np.array([0.6, 0.0, 0.0])                                 # a rigid 0.6 m staff
    dropped = left + np.stack([0.6 + 0.5 * np.sin(t), np.zeros_like(t), np.zeros_like(t)], axis=1)
    assert E.grip_holds(left, held) and not E.grip_holds(left, dropped)


def test_held_out_words_pass_on_two_of_three_seeds_and_unsigned_words_are_not_scored() -> None:
    marks = A.signs()["styles"][A.main_style("ogre")][A.group_of("walk_forward")]
    neutral = A.signs()["neutral"]["walk_forward"]
    ogreish = {q: neutral[q][0] + (1 if way == "high" else -1) * 5 * neutral[q][1] for q, way in marks.items()}
    plain = {q: neutral[q][0] - (1 if way == "high" else -1) * 5 * neutral[q][1] for q, way in marks.items()}
    out = E.held_out_score({"cyclops": [ogreish, ogreish, plain], "yeti": [plain, plain, ogreish],
                            "gladiator": [ogreish, ogreish, ogreish]})
    assert out["words"] == {"cyclops": True, "yeti": False, "gladiator": None}
    assert out["share"] == 0.5 and out["pass"] is False
