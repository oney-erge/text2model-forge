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
    assert sections == {"held_out", "contrast", "invariant", "two_handed", "neutral"}
    assert len([p for p in prompts if p["section"] == "held_out"]) == len(E.HELD_OUT)
    assert all(p["prompt"].endswith(".") and not any(ch.isdigit() for ch in p["prompt"]) for p in prompts)
    assert next(p for p in prompts if p.get("word") == "banshee")["prompt"] == "A banshee drifts forward."


def test_contrast_follows_the_first_archetypes_signs() -> None:
    marks = A.style_marks(A.main_style("zombie"), "walk_forward")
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
    marks = A.style_marks(A.main_style("ogre"), "walk_forward")
    neutral = A.signs()["neutral"]["walk_forward"]
    ogreish = {q: neutral[q][0] + (1 if way == "high" else -1) * 5 * neutral[q][1] for q, way in marks.items()}
    plain = {q: neutral[q][0] - (1 if way == "high" else -1) * 5 * neutral[q][1] for q, way in marks.items()}
    out = E.held_out_score({"cyclops": [ogreish, ogreish, plain], "yeti": [plain, plain, ogreish],
                            "gladiator": [ogreish, ogreish, ogreish]})
    assert out["words"] == {"cyclops": True, "yeti": False, "gladiator": None}
    assert out["share"] == 0.5 and out["pass"] is False



def test_a_held_out_word_is_held_against_a_plain_person_on_the_same_body_and_seed() -> None:
    """A Forge rig reads less lean and a faster strike than 100STYLE's skeleton whatever it does (reviewer, 10 December):
    a held-out word is judged against "A person walks forward." on its body, as the contrast pairs are."""
    marks = A.style_marks(A.main_style("ogre"), "walk_forward")
    plain = {q: 1.0 for q in marks}
    ogreish = {q: 1.0 + (0.1 if way == "high" else -0.1) for q, way in marks.items()}
    out = E.held_out_score({"cyclops": [ogreish, ogreish, plain], "yeti": [plain, plain, ogreish],
                            "raptor": [ogreish]},
                           {"cyclops": [plain] * 3, "yeti": [plain] * 3})
    assert out["words"]["cyclops"] is True and out["words"]["yeti"] is False
    neutral = [p for p in E.prompts() if p["section"] == "neutral"]
    assert {p["prompt"] for p in neutral} == {"A person walks forward."}
    cyclops = next(p for p in E.prompts() if p.get("word") == "cyclops")
    assert any(E.exam_rig(p).joints[0].translation == E.exam_rig(cyclops).joints[0].translation for p in neutral)


# --------------------------------------------------------------------------- the whole exam with a stand-in generator


def _stand_in(styled: bool):
    """A generator that moves a body exactly as its prompt's archetype signs say (``styled``) or the same for every
    prompt (not styled). The qualities are what the exam measures, so it only has to produce those."""
    from text2model_forge.articulation.motion import MotionClip

    def one(spec, prompt, seed, props):
        frames = 60
        rotations = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (frames, len(spec.joints), 1))
        root = np.zeros((frames, 3))
        speed = 0.2 if styled and ("troll" in prompt or "ogre" in prompt or "zombie" in prompt) else 0.6
        root[:, 1] = -np.linspace(0, speed * 2, frames)
        return MotionClip(fps=30.0, joint_ids=[j.joint_id for j in spec.joints], rotations=rotations, root_translation=root)

    return one


def test_the_exam_runs_every_section_with_one_rig_per_compared_pair() -> None:
    out = E.run(_stand_in(styled=False), seeds=(1, 2, 3))
    assert set(out) >= {"held_out", "contrast", "invariant", "two_handed", "pass"}
    assert out["invariant"]["pass"] is True                     # the same motion for every look-only word
    assert out["two_handed"]["clips"] == 9 and out["two_handed"]["pass"] is True     # still arms keep their spacing
    assert len(out["held_out"]["words"]) == len(E.HELD_OUT)
    pair = [p for p in E.prompts() if p["section"] == "contrast"][:2]
    assert E.exam_rig(pair[0]).joints[0].translation == E.exam_rig(pair[1]).joints[0].translation


def test_sampling_the_requests_together_gives_the_same_exam() -> None:
    # Performance pass, 10 December: the release exam hands every request over at once. Same requests, same order.
    one = _stand_in(styled=True)
    asked = []

    def many(requests):
        asked.extend(requests)
        return [one(r["spec"], r["prompt"], r["seed"], r["props"]) for r in requests]

    alone, together = E.run(one, seeds=(1, 2)), E.run(one, seeds=(1, 2), generate_many=many)
    assert together == alone and len(asked) == 2 * len(list(E.prompts()))


def test_the_exam_page_block_shows_verdicts_and_a_failure_to_run() -> None:
    out = E.run(_stand_in(styled=True), seeds=(1,))
    html = E.section_html(out)
    assert "Character exam" in html and "cyclops" in html and "An ice ogre vs A fire ogre" in html
    assert "did not run" in E.section_html({"error": "boom"})
