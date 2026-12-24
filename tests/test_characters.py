"""Characters from words (docs/plan.md; data-curation-plan 11B): movement qualities, the archetype lexicon and its
measured signs, persona captions, held items, the body bank, the floating humanoid and the character fields' contract."""
from __future__ import annotations

import math

import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip, quat_normalize
from text2model_forge.learn.curation import archetypes as A
from text2model_forge.learn.curation import taxonomy as T
from text2model_forge.learn.curation.anatomy import family_from_anatomy
from text2model_forge.learn.curation.profile_d21 import character_errors, style_100
from text2model_forge.learn.motion_qualities import QUALITIES, froude_retime, measure
from text2model_forge.learn.synth import reference as R
from text2model_forge.learn.synth import v3
from text2model_forge.learn.synth.rigs import BODY_BANK, BODY_BUILD, HUMAN_BODY, body_scale, make_rig


def _still(spec, frames: int = 60, *, travel_m_s: float = 0.0) -> MotionClip:
    rotations = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (frames, len(spec.joints), 1))
    root = np.zeros((frames, 3))
    root[:, 1] = -travel_m_s * np.arange(frames) / 30.0               # forward is -Y
    return MotionClip(fps=30.0, joint_ids=[j.joint_id for j in spec.joints], rotations=quat_normalize(rotations),
                      root_translation=root)


# --------------------------------------------------------------------------- movement qualities


def test_a_still_body_has_no_speed_and_no_steps_and_a_gliding_one_has_its_speed() -> None:
    spec = make_rig("humanoid", "L1", seed=1)
    still = measure(spec, _still(spec))
    assert set(still) == set(QUALITIES)
    assert still["speed_h_s"] == pytest.approx(0.0, abs=1e-6) and still["cadence_hz"] == 0.0
    assert still["head_height"] == pytest.approx(1.0, abs=0.02)
    h = body_scale(spec)
    glide = measure(spec, _still(spec, travel_m_s=0.5 * h))
    assert glide["speed_h_s"] == pytest.approx(0.5, rel=0.02)
    assert glide["cadence_hz"] == 0.0                                  # sliding feet are not steps


def test_a_body_without_feet_has_no_cadence() -> None:
    spec = make_rig("marine", seed=2)
    out = measure(spec, _still(spec))
    assert math.isnan(out["cadence_hz"]) and math.isnan(out["stance_h"])


def test_giants_move_slower_by_the_square_root_of_their_height() -> None:
    assert froude_retime(1.75) == pytest.approx(1.0)
    assert 1 / froude_retime(3.0) == pytest.approx(0.76, abs=0.01)     # an ogre steps 0.76 times as often
    assert 1 / froude_retime(50.0) == pytest.approx(0.19, abs=0.01)    # a kaiju 0.19 times


# --------------------------------------------------------------------------- the lexicon and its signs


def _rows(style: str, action: str, speed: float, n: int = 12, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        q = {name: float(rng.normal(1.0, 0.05)) for name in A.SIGN_QUALITIES}
        q["speed_h_s"] = float(speed + rng.normal(0, 0.02))
        rows.append({"row_id": f"{style}-{action}-{k}", "action": action, "style100": style, "qualities": q})
    return rows


def test_a_style_slower_than_neutral_gets_a_low_speed_sign_and_its_rows_fit_it() -> None:
    neutral = _rows("neutral", "walk_forward", 0.45) + _rows("neutral", "strafe", 0.40, seed=1)
    heavy = _rows("heavyset", "walk_forward", 0.25, seed=2) + _rows("heavyset", "strafe", 0.22, seed=3)
    table = A.compute_signs(neutral + heavy, seed_rows={"heavyset": heavy})
    assert table["styles"]["heavyset"]["locomotion"] == {"speed_h_s": "low"}     # nothing else moved
    slow, quick = dict(heavy[0]["qualities"]), dict(neutral[0]["qualities"])
    assert A.fits_style("heavyset", "walk_forward", slow, table) is True
    assert A.fits_style("heavyset", "walk_forward", quick, table) is False
    assert A.fits_style("heavyset", "jump", slow, table) is None                 # no signs measured for jumps



def test_walking_forward_is_judged_by_the_signs_of_forward_walks_not_the_pooled_directions() -> None:
    """A lean that flips with the direction: pooled with backward walks, a style's forward walks missed their own signs
    (reviewer, 10 December: 100STYLE Heavyset 0 of 5)."""
    def lean(rows: list[dict], value: float) -> list[dict]:
        for r in rows:
            r["qualities"]["lean_deg"] = value + float(np.random.default_rng(len(r["row_id"])).normal(0, 0.02))
        return rows

    neutral = lean(_rows("neutral", "walk_forward", 0.45), 1.0) + lean(_rows("neutral", "walk_backward", 0.40, seed=1), 1.0)
    forward = lean(_rows("zombie", "walk_forward", 0.45, n=5, seed=2), 1.5)        # leans into the walk
    backward = lean(_rows("zombie", "walk_backward", 0.40, n=10, seed=3), 0.5)      # and back, walking back
    table = A.compute_signs(neutral + forward + backward, seed_rows={"zombie": forward + backward})
    assert table["styles"]["zombie"]["locomotion"]["lean_deg"] == "low"
    assert table["styles"]["zombie"]["walk_forward"] == {"lean_deg": "high"}
    assert A.fits_style("zombie", "walk_forward", dict(forward[0]["qualities"]), table) is True
    assert A.fits_style("zombie", "walk_backward", dict(backward[0]["qualities"]), table) is True


def test_persona_captions_name_the_archetype_with_its_verb_and_never_a_held_out_word() -> None:
    text = A.persona_caption("ogre", "humanoid", "walk_forward", key="row-1", direction="forward")
    word = text.split()[1]
    assert word in A.lexicon()["ogre"]["words"] and text.endswith("lumbers forward.")
    assert not set(text.lower().strip(".").split()) & A.held_out_words()
    words = {A.pick_word("noble", f"r{k}") for k in range(60)}
    assert words <= set(A.lexicon()["noble"]["words"])                            # no "queen" or "king" by default
    assert {A.pick_word("noble", f"r{k}", sex="female") for k in range(60)} & {"queen", "lady"}


def test_every_held_out_word_is_kept_out_of_the_words_captions_use() -> None:
    lexicon = A.lexicon()
    used = {w for a in lexicon.values() for key in ("words", "words_female", "words_male") for w in a.get(key, [])}
    assert not used & A.held_out_words()
    for entry in lexicon.values():
        assert entry["family"] in T.FAMILY_SUBJECT


def test_100styles_style_key_comes_from_its_caption() -> None:
    assert style_100("heavyset style: walking forward") == "heavyset"
    assert style_100("Left Hop style: hopping") == "lefthop"
    assert style_100("a person walks") is None


# --------------------------------------------------------------------------- actions, held items, bodies


def test_casting_shooting_and_dodging_are_actions_with_their_words() -> None:
    assert T.propose_actions("a wizard casts a spell", "humanoid") == ["cast"]
    assert T.propose_actions("he fires a pistol", "humanoid") == ["shoot"]
    assert T.propose_actions("she dodges to the left", "humanoid") == ["dodge"]
    assert T.caption("humanoid", "walk_forward", direction="forward", subject="An ogre", verb="lumbers") == \
        "An ogre lumbers forward."


def test_held_items_are_said_once_and_a_shield_is_on_the_arm() -> None:
    assert v3.props_phrase((v3.SWORD, v3.SHIELD)) == "holding a sword in the right hand and a shield on the left arm"
    assert v3.props_phrase((v3.SWORD, v3.SHIELD), "blocks with a shield") == "holding a sword in the right hand"
    assert v3.props_phrase((("sword", "r", "one_hand"), ("sword", "l", "one_hand")), "slashes with two swords") == ""
    assert v3.props_phrase(()) == ""


def test_mirroring_a_character_swaps_prop_hands_in_metadata_and_captions():
    recipe = v3.RECIPES["humanoid"]["walk_sword_shield"]
    body = next(b for b in BODY_BANK if v3.persona_captions("humanoid", recipe, {}, b, "k"))
    spec = make_rig("humanoid", "L1", seed=1, subject=body)
    params = {"mirrored": True}
    fields = v3.character_fields("humanoid", recipe, params, body, spec, _still(spec), "k")
    assert [(prop["category"], prop["hand"]) for prop in fields["props"]] == [("sword", "l"), ("shield", "r")]
    assert fields["persona_captions"]
    for text in [v3.caption("humanoid", recipe, params), *fields["persona_captions"]]:
        assert "a sword in the left hand and a shield on the right arm" in text


def test_human_recipes_name_human_clips_and_actions_people_have() -> None:
    keys = [r.key for r in v3.HUMAN_RECIPES]
    assert len(keys) == len(set(keys))
    for recipe in v3.HUMAN_RECIPES:
        assert all(source.startswith("human:") for source in recipe.sources())
        assert "humanoid" in T.ACTIONS[recipe.action].tier, recipe.key
        assert recipe.source_style in ("mocap", "keyframed")
        assert all(hand in ("l", "r", "both") for _, hand, _ in recipe.props)
        assert all(p in A.lexicon() for p in recipe.personas)
        assert all(b in BODY_BANK for b in recipe.bodies)


def test_the_body_bank_has_a_build_for_every_body_and_fantasy_bodies_differ_in_shape() -> None:
    assert set(BODY_BANK) <= set(BODY_BUILD)
    assert {"ogre", "troll", "orc", "dwarf", "goblin", "elf"} <= set(HUMAN_BODY)
    base, ogre, goblin = (body_scale(make_rig("humanoid", "L1", seed=1, subject=s)) for s in ("person", "ogre", "goblin"))
    assert ogre > 1.2 * base and goblin < 0.75 * base
    rigs = v3.rigs_for("humanoid", 13)
    assert [v3.body_of(rig_id) for rig_id, _, _ in rigs] == list(BODY_BANK)


def test_a_rigs_body_decides_which_persona_a_recipe_gives() -> None:
    recipe = v3.RECIPES["humanoid"]["walk_large"]
    assert recipe.bodies and "base" not in recipe.bodies
    ogre = v3.persona_captions("humanoid", recipe, {"travel_h_s": 0.3}, "ogre", "k")
    assert ogre and all(c.split()[1] in A.lexicon()["ogre"]["words"] + A.lexicon()["orc"]["words"] for c in ogre)
    strike = v3.RECIPES["humanoid"]["strike_sword"]
    assert v3.persona_captions("humanoid", strike, {}, "elf", "k") == []           # an elf is not one of its fighters
    assert v3.persona_captions("humanoid", strike, {}, "", "k") == []



def test_a_persona_style_recipe_says_its_persona_on_the_base_body_with_its_verb_and_the_plain_verb() -> None:
    """The archetype exam asks "An ogre walks forward." on the base body; D7 only ever said a persona on its own body
    (persona style, 10 December)."""
    from dataclasses import replace

    recipe = v3.Recipe("walk_forward", ("s000:100style-Heavyset_FW",), lead="none", personas=("ogre",),
                       persona_any_body=True, name="walk_ogre_heavyset")
    captions = v3.persona_captions("humanoid", recipe, {"source_travel_h_s": 0.6}, "base", "row-1")
    words = A.lexicon()["ogre"]["words"]
    assert len(captions) == 2 and all(c.split()[1] in words for c in captions), captions
    assert "lumbers forward" in captions[0] and "walks forward" in captions[1], captions
    assert v3.persona_captions("humanoid", replace(recipe, persona_any_body=False), {}, "base", "row-1") == []


# --------------------------------------------------------------------------- the floating humanoid


def test_a_floating_humanoid_has_arms_a_head_no_legs_and_a_tail() -> None:
    spec = make_rig("floating", "L1", seed=4)
    anatomy = family_from_anatomy(spec)
    assert anatomy.family == "floating" and anatomy.legs == 0 and anatomy.arms == 2, anatomy.evidence
    assert any((j.semantic or "").startswith("tail_") for j in spec.joints)
    mapping = R.role_mapping("mesh2motion/human", spec)
    assert {"pelvis", "head", "hand_l", "hand_r"} <= {next(j.semantic for j in spec.joints if j.joint_id == k) for k in mapping}


def test_a_floating_spirit_drifts_and_hovers_and_its_personas_are_spirits() -> None:
    drift = v3.RECIPES["floating"]["drift"]
    assert v3.caption("floating", drift, {"travel_h_s": 0.4}) == "A floating spirit drifts forward."
    assert v3.caption("floating", v3.RECIPES["floating"]["idle"], {}) == "A floating spirit hovers in place."
    personas = v3.persona_captions("floating", drift, {"travel_h_s": 0.4}, "", "k")
    assert len(personas) == 2 and all(c.split()[1] in A.lexicon()["spirit"]["words"] for c in personas)


# --------------------------------------------------------------------------- the contract


def test_the_verifier_refuses_held_out_words_bad_items_styles_and_bodies() -> None:
    good = {"row_id": "r", "text": {"caption_canonical": "A person walks.", "persona_captions": ["An ogre lumbers."]},
            "props": [{"category": "sword", "hand": "r", "grip": "one_hand"}], "source_style": "keyframed",
            "body": {"bank_id": "ogre", "build": "hulking", "height_m": 2.3}}
    assert character_errors(good) == []
    leak = {**good, "text": {**good["text"], "persona_captions": ["A cyclops lumbers."]}}
    assert any("held-out" in e for e in character_errors(leak))
    assert character_errors({**good, "props": [{"category": "sword", "hand": "left"}]})
    assert character_errors({**good, "source_style": "anime"})
    assert character_errors({**good, "body": {"bank_id": "ogre"}})
    assert character_errors({"row_id": "plain", "text": {"caption_canonical": "A person walks."}}) == []


def test_a_floating_rows_body_is_its_family_so_the_verifier_accepts_it() -> None:
    # 7 December: floating rows were written with an empty bank id (no body-bank body), and all 289 failed verify.
    spec = make_rig("floating", "L1", seed=4)
    fields = v3.character_fields("floating", v3.RECIPES["floating"]["idle"], {}, "", spec, _still(spec), "k")
    assert fields["body"]["bank_id"] == "floating"
    row = {"row_id": "r", "text": {"caption_canonical": "A floating spirit hovers in place.",
                                   "persona_captions": fields["persona_captions"]},
           "props": fields["props"], "source_style": fields["source_style"], "body": fields["body"]}
    assert character_errors(row) == []


# --------------------------------------------------------------------------- the Character Card


def test_a_card_read_from_words_finds_the_archetype_the_held_items_and_what_only_changes_looks() -> None:
    from text2model_forge.character_card import fallback_card, motion_request

    card = fallback_card("an ice ogre with a club")
    assert (card.family, card.archetype, card.build) == ("humanoid", "ogre", "hulking")
    assert [(h.category, h.hand) for h in card.held_items] == [("club", "r")] and card.looks_only == ["ice"]
    assert card.motion_caption == "An ogre stands idle, holding a club in the right hand."
    request = motion_request(card, "an ice ogre with a club", "walk_forward", direction="forward")
    assert request["texts"][1] == "An ogre lumbers forward, holding a club in the right hand."
    assert request["retime"] == pytest.approx(froude_retime(card.height_m), abs=1e-3) and request["retime"] > 1.2
    fire = fallback_card("a fire ogre with a club")
    assert motion_request(fire, "", "walk_forward", direction="forward")["texts"][1] == request["texts"][1]   # looks only
    assert fallback_card("a djinn").family == "floating" and fallback_card("a kaiju").height_m >= 30
    assert fallback_card("a knight with a sword and shield").held_items[1].hand == "l"
    assert fallback_card("a queen holding a scepter").sex == "female"


def test_a_word_no_dataset_has_is_placed_by_the_model_and_captioned_in_words_the_motion_model_knows() -> None:
    from text2model_forge.character_card import fallback_card, motion_caption, parse_card

    assert fallback_card("a cyclops with a club").archetype is None                # the fallback never guesses
    answer = ('Here is the card: {"source": "a cyclops with a club", "family": "humanoid", "archetype": "ogre", '
              '"height_m": 4.5, "build": "hulking", "locomotion": "walks", "qualities": ["heavy", "slow"], '
              '"held_items": [{"category": "club", "hand": "r", "grip": "one_hand"}], "looks_only": [], "sex": "", '
              '"motion_caption": "A cyclops lumbers forward."}')
    card = parse_card(answer)
    caption = motion_caption(card, "walk_forward", direction="forward")
    assert caption.endswith("lumbers forward, holding a club in the right hand.")
    assert "cyclops" not in caption.lower()                                          # a held-out word stays out
    with pytest.raises(ValueError):
        parse_card(answer.replace('"ogre"', '"cyclops"'))                              # not an archetype of the lexicon


def test_every_card_field_becomes_a_measured_check() -> None:
    from text2model_forge.character_card import fallback_card, motion_checks

    card = fallback_card("an ogre with a club")
    heavy = {"strike_h_s": 0.1, "arm_swing_h": 0.04, "hands_forward_h": 0.02, "hands_spread_h": 0.5, "jerk_log": 1.0}
    checks = {c["field"]: c for c in motion_checks(card, "walk_forward", heavy, family_read="humanoid",
                                                    held_rigid={"club": True})}
    assert checks["family"]["passed"] and checks["held:club"]["passed"]
    assert checks["archetype"]["passed"] in (True, None)                                 # None before signs are measured
    wrong = motion_checks(card, "walk_forward", heavy, family_read="quadruped", held_rigid={"club": False})
    assert [c["passed"] for c in wrong[:2]] == [False, False]


# --------------------------------------------------------------------------- held-item locomotion by layering (D7.5)


def _twisting(spec, frames: int = 40, amp: float = 0.4, seed: int = 0) -> MotionClip:
    """Every joint turning a little about its own axis, the spine twisting by ``amp`` radians."""
    from text2model_forge.articulation.motion import axis_angle_to_quat

    rng = np.random.default_rng(seed)
    angles = rng.normal(0, 0.15, size=(frames, len(spec.joints), 3)) * np.sin(np.linspace(0, 6, frames))[:, None, None]
    for n, j in enumerate(spec.joints):
        if j.semantic in v3.HOLD_SPINE:
            angles[:, n] = [0.0, 0.0, 1.0] * (0.2 + amp * np.sin(np.linspace(0, 6, frames)))[:, None]
    norms = np.linalg.norm(angles, axis=-1, keepdims=True)
    q = axis_angle_to_quat(angles / np.maximum(norms, 1e-9), norms[..., 0])
    return MotionClip(fps=30.0, joint_ids=[j.joint_id for j in spec.joints], rotations=q,
                      root_translation=np.zeros((frames, 3)))


def test_layering_takes_the_arms_from_the_hold_and_everything_else_from_the_body() -> None:
    spec = make_rig("humanoid", "L2", seed=2)
    body, hold = _twisting(spec, seed=1), _twisting(spec, frames=25, seed=2)
    out = v3.layer_hold(spec, body, hold, "r")
    arms = v3.arm_joints(spec, "r")
    named = {spec.joints[n].semantic for n in arms}
    assert {"clavicle_r", "upper_arm_r", "lower_arm_r", "hand_r", "index_01_r"} <= named and "hand_l" not in named
    frames = np.arange(body.frames) % hold.frames
    assert np.allclose(out.rotations[:, arms], hold.rotations[frames][:, arms])
    legs = [n for n, j in enumerate(spec.joints) if (j.semantic or "").startswith(("thigh", "calf", "foot", "hand_l"))]
    assert np.allclose(out.rotations[:, legs], body.rotations[:, legs])


def test_a_two_handed_hold_keeps_the_hands_spacing_while_the_torso_twists_less() -> None:
    from text2model_forge.articulation.motion import clip_world, joint_positions

    spec = make_rig("humanoid", "L2", seed=2)
    body, hold = _twisting(spec, amp=0.5, seed=3), _twisting(spec, frames=1, amp=0.0, seed=4)   # a still hold pose
    out = v3.layer_hold(spec, body, hold, "both")
    sem = {j.semantic: n for n, j in enumerate(spec.joints) if j.semantic}
    p = joint_positions(clip_world(spec, out))
    spacing = np.linalg.norm(p[:, sem["hand_l"]] - p[:, sem["hand_r"]], axis=1)
    assert np.ptp(spacing) < 1e-6                                       # rigid: both arms hang from the chest
    chest = sem["chest"]
    twist = lambda clip: np.ptp(2 * np.arccos(np.clip(np.abs(clip.rotations[:, chest, 3]), 0, 1)))
    assert twist(out) < 0.5 * twist(body)                                # the torso keeps 30% of its swing


# --------------------------------------------------------------------------- rule 1.3: the benchmark stays out


def test_no_character_recipe_lead_in_or_hold_uses_a_benchmark_clip() -> None:
    # Reviewer, 8 December: 42 of Mesh2Motion's human clips are benchmark rig 2's performances (Quaternius's Universal
    # Animation Library, volume 1), evaluation only; the D7 recipes used them (the plain walk, sword idle, spells, ...).
    from text2model_forge.learn.curation.benchmarks import UAL1_IN_MESH2MOTION, is_benchmark_reference

    recipes = list(v3.RECIPES["humanoid"].values()) + list(v3.RECIPES["floating"].values()) + list(v3.FILL_RECIPES["floating"].values())
    used = {c.split(":")[-1] for r in recipes for c in [*r.sources(), r.idle, r.hold] if c}
    assert not used & UAL1_IN_MESH2MOTION, sorted(used & UAL1_IN_MESH2MOTION)
    assert is_benchmark_reference("mesh2motion/human:Walk") and not is_benchmark_reference("mesh2motion/human:Walk_Relaxed")
    assert not is_benchmark_reference("mesh2motion/dragon:Walk") and not is_benchmark_reference(None)


def test_verify_refuses_a_benchmark_lead_in_or_hold_not_only_the_reference() -> None:
    # Reviewer, 8 December: the lead-in idle was not recorded, so verify could not see a row that only idled on Idle_A.
    from text2model_forge.learn.curation.profile_d21 import benchmark_errors

    def row(**params):
        return {"row_id": "r", "lineage": {"reference": "mesh2motion/human:Walk_Relaxed", "params": params}}

    assert benchmark_errors(row()) == []
    assert benchmark_errors(row(lead_idle="mesh2motion/human:Idle_A"))
    assert benchmark_errors(row(hold="human:Idle_Sword"))
    assert benchmark_errors(row(hold="human:One Hand Weapon Idle", lead_idle="mesh2motion/human:Idle_Subtle")) == []
    spec_family = v3.RECIPES["humanoid"]
    lead = next(r for r in spec_family.values() if r.lead in ("both", "in") and not r.idle)
    assert lead  # a recipe that takes the default lead-in idle exists, so the record matters
