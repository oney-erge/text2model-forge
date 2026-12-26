"""Procedural creature fills (data plan 11C; learn/synth/creature_edits): turns, flinches and deaths, their mirrors, their
own checks, and the fill recipes that keep the reviewed sets apart."""
from __future__ import annotations

import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions
from text2model_forge.learn.curation import taxonomy as T
from text2model_forge.learn.synth import creature_edits as E
from text2model_forge.learn.synth import reference as R
from text2model_forge.learn.synth import v3
from text2model_forge.learn.synth.rigs import body_scale, legs, make_rig


def _still(spec, frames: int = 120) -> MotionClip:
    rotations = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (frames, len(spec.joints), 1))
    return MotionClip(fps=30.0, joint_ids=[j.joint_id for j in spec.joints], rotations=rotations,
                      root_translation=np.zeros((frames, 3)))


@pytest.mark.parametrize("seed", (0, 1, 2, 3))
def test_a_turn_turns_by_the_asked_angle_in_place(seed: int) -> None:
    spec = make_rig("dragon", "L1", seed=1)
    out, params = E.apply("turn", spec, _still(spec), "dragon", np.random.default_rng(seed))
    ok, why, numbers = E.measure_edit("turn", spec, out, params)
    assert ok, why
    assert abs(params["turn_deg"]) in E.TURN_ANGLES
    assert numbers["turned_deg"] == pytest.approx(params["turn_deg"], abs=2.0)
    start = E.heading_deg(spec, out)[:10]
    assert np.abs(start).max() < 1.0                                       # it starts facing ahead and eases in


def test_a_snake_turns_along_its_path_and_a_straight_swim_does_not_count_as_a_turn() -> None:
    spec = make_rig("serpent", seed=1)
    out, params = E.apply("turn", spec, _still(spec), "serpent", np.random.default_rng(3), speed=(0.4, 0.4))
    ok, why, _ = E.measure_edit("turn", spec, out, params)
    assert ok, why
    root = joint_positions(clip_world(spec, out))[:, 0, :2]
    assert np.linalg.norm(root[-1] - root[0]) > 0.3 * body_scale(spec)      # it travelled
    straight = _still(spec)
    straight.root_translation[:, 1] = -np.linspace(0, body_scale(spec), straight.frames)
    ok, why, _ = E.measure_edit("turn", spec, straight, {"turn_deg": 90.0, "travel_h_s": 0.4})
    assert not ok and "turned" in why


def test_a_mirrored_turn_and_hit_read_the_other_way() -> None:
    assert E.mirrored({"turn_deg": 90.0})["turn_deg"] == -90.0
    assert E.mirrored({"hit_from": "left"})["hit_from"] == "right"
    assert E.mirrored({"hit_from": "front"})["hit_from"] == "front"
    assert E.mirrored({"roll_deg": 178.0})["roll_deg"] == -178.0
    assert E.mirrored({"turn_deg": 90.0, "other": 1})["other"] == 1


@pytest.mark.parametrize("seed", (0, 1, 2, 3))
def test_a_flinch_jolts_the_body_and_settles(seed: int) -> None:
    spec = make_rig("bird", seed=2)
    out, params = E.apply("flinch", spec, _still(spec), "bird", np.random.default_rng(seed))
    ok, why, numbers = E.measure_edit("flinch", spec, out, params)
    assert ok, why
    assert numbers["jolt_h"] >= 0.04 and numbers["settle_h"] <= 0.04
    head = next(n for n, j in enumerate(spec.joints) if j.semantic == "head")
    moved = np.linalg.norm(np.diff(joint_positions(clip_world(spec, out))[:, head], axis=0), axis=1)
    assert moved.max() > 5 * np.median(moved)                              # a sharp jolt, then still
    ok, why, _ = E.measure_edit("flinch", spec, _still(spec), {"hit_from": "front"})
    assert not ok and "only" in why                                        # a still body has not been hit


def test_a_dead_fish_rolls_belly_up_and_sinks_without_going_under_the_floor() -> None:
    spec = make_rig("marine", seed=1)
    base = _still(spec)
    base.root_translation[:, 2] = 1.0 * body_scale(spec)                    # swimming above the floor
    out, params = E.apply("belly_up", spec, base, "marine", np.random.default_rng(0))
    ok, why, numbers = E.measure_edit("belly_up", spec, out, params)
    assert ok, why
    assert numbers["tilt_deg"] > 150 and numbers["drop_h"] > 0.5
    assert joint_positions(clip_world(spec, out))[..., 2].min() > -1e-6


def test_a_dying_spirit_sinks_with_its_arms_hanging() -> None:
    spec = make_rig("floating", "L1", seed=1)
    base = _still(spec)
    base.root_translation[:, 2] = 0.8 * body_scale(spec)
    out, params = E.apply("fade", spec, base, "floating", np.random.default_rng(0))
    ok, why, numbers = E.measure_edit("fade", spec, out, params)
    assert ok, why
    sem = {j.semantic: n for n, j in enumerate(spec.joints) if j.semantic}
    p = joint_positions(clip_world(spec, out))
    spread = lambda f: abs(p[f, sem["hand_l"], 0] - p[f, sem["hand_r"], 0])
    assert spread(-1) < 0.7 * spread(0)                                      # the arms come down to the sides
    assert p[..., 2].min() > -0.02 * body_scale(spec)


def test_planting_is_kept_only_while_it_does_not_jerk_the_body(monkeypatch) -> None:
    spec = make_rig("arthropod", seed=1)
    clip = _still(spec)
    feet = R.feet_of(spec, "arthropod")
    from text2model_forge.articulation import ik

    def jerky(c, spec_, ids, contacts=None, **kw):
        q = c.rotations.copy()
        q[::2, 1] = [0.0, 0.2, 0.0, 0.98]                                  # every other frame, a leg flips
        return MotionClip(fps=c.fps, joint_ids=c.joint_ids, rotations=q, root_translation=c.root_translation)

    monkeypatch.setattr(E, "plant_contacts", jerky)
    out, planted = E._planted(spec, clip, feet, np.zeros((clip.frames, len(feet)), bool))
    assert not planted and out is clip
    monkeypatch.setattr(E, "plant_contacts", ik.plant_contacts)
    out, planted = E._planted(spec, clip, feet, np.zeros((clip.frames, len(feet)), bool))
    assert planted                                                          # nothing to correct: kept


def test_fill_recipes_are_apart_from_the_reviewed_recipes_and_fill_only_empty_cells() -> None:
    for family, recipes in v3.FILL_RECIPES.items():
        for key, recipe in recipes.items():
            assert recipe.edit in E.EDITS and not recipe.envelope, (family, key)
            assert family in T.ACTIONS[recipe.action].tier, (family, recipe.action)
        existing = {r.action for r in v3.RECIPES[family].values() if not r.edit}
        assert not existing & {r.action for r in recipes.values()}, family         # never doubles a reference clip's cell
        # A reviewed set carries an edit only where its source's footwork asks for it (the horse's turn-in-place).
        assert all(r.source_turn for r in v3.RECIPES[family].values() if r.edit)


def test_a_fill_variant_on_a_self_reference_is_accepted_and_captioned_with_its_direction() -> None:
    spec = make_rig("dragon", seed=3)
    R.ROLE_MAPS["test/fill"] = {j.semantic: j.joint_id for j in spec.joints if j.semantic}
    walk = _still(spec, 30)
    walk.source = "test"
    names = [j.joint_id for j in spec.joints]
    for n, leg in enumerate(legs(spec)):                          # legs that step: a body turned without a step is no turn (22 December)
        half = np.radians(40.0) * np.sin(np.linspace(0, 2 * np.pi, 30) + n * np.pi / 2) / 2
        walk.rotations[:, names.index(leg.upper), 0], walk.rotations[:, names.index(leg.upper), 3] = np.sin(half), np.cos(half)
    reference = {"spec": spec, "clips": {"Walk": walk}, "rig": "test/fill", "source_sha256": "t", "fps_source": 30.0}
    recipe = v3.FILL_RECIPES["dragon"]["turn"]
    try:
        for seed in range(6):
            clip, params = v3.make_variant(recipe, {"fill": reference}, make_rig("dragon", seed=11), "dragon",
                                           np.random.default_rng(seed), {})
            ok, reasons, numbers = v3.accept(recipe, make_rig("dragon", seed=11), clip, "dragon", params)
            assert ok, reasons
            text = v3.caption("dragon", recipe, params)
            side = "left" if params["turn_deg"] > 0 else "right"
            expected = f"A dragon turns around, turning {side}." if abs(params["turn_deg"]) >= 135 else f"A dragon turns {side}."
            assert text == expected
            assert np.sign(numbers["turned_deg"]) == np.sign(params["turn_deg"])    # mirrored variants too
    finally:
        R.ROLE_MAPS.pop("test/fill", None)


def test_a_floating_spirit_may_die_and_says_so() -> None:
    assert "floating" in T.ACTIONS["die"].tier
    assert v3.caption("floating", v3.FILL_RECIPES["floating"]["die"], {}) == "A floating spirit sinks to the ground and dies."


# --------------------------------------------------------------------------- the iguana (lizards and crocodiles)


@pytest.mark.parametrize("subject", ("lizard", "crocodile"))
def test_the_iguana_maps_onto_every_joint_of_a_reptile_body(subject: str) -> None:
    target = make_rig("quadruped", "L2", seed=4, subject=subject)
    mapping = R.role_mapping("mesh2motion/iguana", target)
    unmapped = {j.semantic for j in target.joints if j.joint_id not in mapping}
    assert unmapped <= {"ear_l", "ear_r"}, sorted(unmapped)
    dog = make_rig("quadruped", "L2", seed=4)
    assert body_scale(target) / dog.joints[0].translation[2] != body_scale(dog) / dog.joints[0].translation[2]


def test_a_lizard_rig_is_low_and_long_tailed_and_its_caption_says_what_it_is() -> None:
    rigs = v3.rigs_for("quadruped", 4, 200, ("lizard", "crocodile"))
    assert [r.rsplit("-", 1)[-1] for r, _, _ in rigs] == ["lizard", "crocodile", "lizard", "crocodile"]
    walk = v3.LIZARD_RECIPES["walk_forward"]
    assert v3.subject_caption("lizard", "quadruped", walk, {"travel_h_s": 0.3}) == "A lizard walks forward."
    assert v3.subject_caption("iguana", "quadruped", walk, {}) == "An iguana walks forward."
    turn = None
    assert "turn" not in v3.LIZARD_RECIPES              # reviewer, 8 December: lizard turns skate


@pytest.mark.parametrize("subject", ("lizard", "crocodile"))
def test_reptile_bodies_stand_on_four_legs_with_their_tails_above_the_floor(subject: str) -> None:
    from text2model_forge.articulation.motion import rest_world
    from text2model_forge.learn.synth.rigs import SUBJECT_BODY, legs

    for seed in (0, 1, 2, 3, 4):
        spec = make_rig("quadruped", "L2", seed=seed, subject=subject)
        assert joint_positions(rest_world(spec))[:, 2].min() >= -1e-6 and len(legs(spec)) == 4
    assert subject not in SUBJECT_BODY                  # the dog-posed animals are a different table


def test_a_turn_clip_that_only_steps_is_turned_the_way_its_footwork_goes() -> None:
    # Reviewer, 8 December: Mesh2Motion's horse Turn_Left and Turn_Right step round but never rotate the body (a game
    # engine turns the character), so D6 v3's 60 quadruped "turns around" rows did not turn at all.
    spec = make_rig("quadruped", seed=3)
    R.ROLE_MAPS["test/horse"] = {j.semantic: j.joint_id for j in spec.joints if j.semantic}
    stepping = {"Turn_Left": _still(spec, 140), "Turn_Right": _still(spec, 140)}
    reference = {"horse": {"spec": spec, "clips": stepping, "rig": "test/horse", "source_sha256": "t", "fps_source": 30.0}}
    recipe = v3.RECIPES["quadruped"]["turn"]
    try:
        for seed in range(8):
            target = make_rig("quadruped", seed=101)
            clip, params = v3.make_variant(recipe, reference, target, "quadruped", np.random.default_rng(seed), {})
            want = 90.0 if "Turn_Left" in params["reference"] else -90.0
            want = -want if params.get("mirrored") else want
            assert params["turn_deg"] == want
            assert E.heading_deg(target, clip)[-1] == pytest.approx(want, abs=2.0)
            assert v3.caption("quadruped", recipe, params) == f"A four-legged animal turns {'left' if want > 0 else 'right'}."
    finally:
        R.ROLE_MAPS.pop("test/horse", None)



def test_a_dive_tips_the_nose_down_and_falls_but_ends_in_the_air() -> None:
    """No bird or dragon dive existed in training (reviewer, 11 December); a first sketch pitched the nose up."""
    for family in ("bird", "dragon"):
        spec = make_rig(family, seed=5)
        h = body_scale(spec)
        rest = MotionClip.rest(spec)
        rotations = np.repeat(rest.rotations, 120, axis=0)
        root = np.zeros((120, 3))
        root[:, 2] = 3.0 * h                                      # gliding high
        root[:, 1] = -np.linspace(0.0, 4.0 * h, 120)
        glide = MotionClip(fps=30.0, joint_ids=rest.joint_ids, rotations=rotations, root_translation=root)
        clip, params = E.dive(spec, glide, family, np.random.default_rng(0))
        ok, why, numbers = E.measure_edit("dive", spec, clip, params)
        assert ok, (family, why, numbers)
        assert numbers["nose_down_deg"] >= 15.0 and numbers["drop_h"] >= 1.0
        assert joint_positions(clip_world(spec, clip))[-1, :, 2].min() >= E.DIVE_END_H * h - 1e-6
