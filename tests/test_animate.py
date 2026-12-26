"""The checked hand-over (``forge_motion.animate``, 11 December): the model's sample when it passes the action's rule,
else the library's clip that does, and never a clip that fails a rule."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import animate as A  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth import v3  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _clip(tag: float) -> MotionClip:
    return MotionClip(fps=30.0, joint_ids=["a"], rotations=np.zeros((2, 1, 4)), root_translation=np.full((2, 3), tag))


def _rule(passing: set[float], unruled: set[float] = frozenset()):
    def score(spec, family, action, clip):
        tag = float(clip.root_translation[0, 0])
        return {"rule": None if tag in unruled else "r", "pass": None if tag in unruled else tag in passing}
    return score


def test_the_first_passing_model_sample_is_handed_over(monkeypatch) -> None:
    monkeypatch.setattr(A, "score", _rule({2.0}))
    out = A.animate(make_rig("humanoid", seed=1), "humanoid", "run", "A person runs.",
                    sample=lambda spec, prompt, seed: _clip(float(seed)), references={})
    assert out["source"] == "model" and out["seed"] == 2 and out["checked"] is True
    assert [t["pass"] for t in out["tried"]] == [False, True]


def test_corrected_motion_cannot_displace_a_passing_raw_motion(monkeypatch) -> None:
    monkeypatch.setattr(A, "score", _rule({1}))
    spec = make_rig("humanoid", seed=1)
    out = A.animate(spec, "humanoid", "walk_in_place", "A person walks in place.",
                    sample=lambda spec, prompt, seed: _clip(seed),
                    finish=lambda spec, action, clip: _clip(9), seeds=(1,), use_library=False)
    assert out["mode"] == "raw" and out["checked"]
    assert [(row["mode"], row["pass"]) for row in out["tried"]] == [("corrected", False), ("raw", True)]


def test_when_no_sample_passes_the_library_clip_that_passes_is_handed_over(monkeypatch) -> None:
    monkeypatch.setattr(A, "score", _rule({9.0}))
    monkeypatch.setattr(v3, "make_variant", lambda recipe, refs, spec, family, rng, on_rig, **kw: (_clip(9.0), {"reference": "r:x"}))
    monkeypatch.setattr(v3, "accept", lambda recipe, spec, clip, family, params: (True, [], {}))
    out = A.animate(make_rig("humanoid", seed=1), "humanoid", "walk_forward", "A person walks forward.",
                    sample=lambda spec, prompt, seed: _clip(0.0), references={})
    assert out["source"] == "library" and out["checked"] is True and out["reference"] == "r:x"
    assert sum(t["source"] == "model" for t in out["tried"]) == 3


def test_a_clip_that_fails_its_rule_is_never_handed_over(monkeypatch) -> None:
    monkeypatch.setattr(A, "score", _rule(set()))
    monkeypatch.setattr(v3, "make_variant", lambda recipe, refs, spec, family, rng, on_rig, **kw: (_clip(9.0), {}))
    monkeypatch.setattr(v3, "accept", lambda recipe, spec, clip, family, params: (True, [], {}))
    out = A.animate(make_rig("humanoid", seed=1), "humanoid", "walk_forward", "A person walks forward.",
                    sample=lambda spec, prompt, seed: _clip(0.0), references={})
    assert out["clip"] is None and out["source"] is None and "why" in out


def test_an_action_no_rule_reads_comes_from_the_model_marked_unchecked_when_the_library_has_none(monkeypatch) -> None:
    monkeypatch.setattr(A, "score", _rule(set(), unruled={1.0, 2.0, 3.0}))
    monkeypatch.setattr(A, "library_recipes", lambda family, action: [])
    out = A.animate(make_rig("humanoid", seed=1), "humanoid", "dance", "A person dances.",
                    sample=lambda spec, prompt, seed: _clip(float(seed)), references={})
    assert out["source"] == "model" and out["checked"] is False and out["seed"] == 1


def test_the_library_walks_in_place_from_walk_cycles_and_strikes_with_its_weapon_recipes() -> None:
    in_place = A.library_recipes("humanoid", "walk_in_place")
    assert in_place and all(r.action == "walk_forward" and not r.walk and r.travel is None for r in in_place)
    assert {r.key for r in A.library_recipes("humanoid", "attack_strike")} >= {"strike_sword"}


def test_a_crab_walk_is_turned_to_its_facing_and_a_straight_or_stationary_one_is_left_alone() -> None:
    """Run 9 walked straight but 4-22 degrees off its facing; delivery turns the path to the facing (11 December)."""
    from forge_motion.deliver import align_travel
    from forge_motion.exam import measure

    spec = make_rig("humanoid", seed=8)
    rest = MotionClip.rest(spec)

    def walk(angle_deg: float, length: float = 3.0) -> MotionClip:
        path = np.zeros((120, 3))
        a = np.radians(angle_deg)                                    # 0: straight ahead (-Y)
        path[:, 0] = np.sin(a) * np.linspace(0.0, length, 120)
        path[:, 1] = -np.cos(a) * np.linspace(0.0, length, 120)
        return MotionClip(fps=30.0, joint_ids=rest.joint_ids, rotations=np.repeat(rest.rotations, 120, axis=0),
                          root_translation=path)

    crab = walk(15.0)
    assert measure(spec, crab)["lateral_h"] > 0.15
    fixed, turned = align_travel(spec, crab)
    assert abs(turned + 15.0) < 0.5 and measure(spec, fixed)["lateral_h"] < 0.02
    assert align_travel(spec, walk(0.0))[1] == 0.0                   # already straight
    assert align_travel(spec, walk(15.0, length=0.1))[1] == 0.0      # hardly travels
    # 23 December: a path far off the facing of the first second is no crab walk; turned, T2's jogs ran backwards.
    assert align_travel(spec, walk(120.0))[1] == 0.0 and align_travel(spec, walk(-170.0))[0].root_translation[-1, 1] > 0


def test_the_library_dives_from_the_familys_glide() -> None:
    dives = A.library_recipes("dragon", "dive")
    assert [r.edit for r in dives] == ["dive"] and dives[0].airborne


def test_a_prompt_names_its_character_by_the_lexicons_longest_word_held_out_words_included() -> None:
    from forge_motion.characters import archetype_of

    assert archetype_of("A cyclops lumbers forward.") == ("ogre", "cyclops")
    assert archetype_of("An old person walks.") == ("elder", "old person")
    assert archetype_of("A person walks forward.") is None


def test_a_named_character_gets_its_own_checked_clip_first_and_falls_back_without_one(monkeypatch) -> None:
    """Characters by style lookup (11 December): training did not teach them (run 8: pairs 12.5%)."""
    from forge_motion import characters as C

    seen = []

    def lookup(spec, family, archetype, action, seed=0, references=None, accept=None):
        seen.append(archetype)
        if archetype == "zombie":
            return {"clip": _clip(5.0), "recipe": "walk_zombie", "reference": "r", "checked": True, "signs": True, "tried": []}
        return {"clip": None, "tried": [{"recipe": "x"}], "why": "none"}

    monkeypatch.setattr(C, "character_clip", lookup)
    monkeypatch.setattr(A, "score", _rule({1.0}))
    rig = make_rig("humanoid", seed=1)
    out = A.animate(rig, "humanoid", "walk_forward", "A zombie walks forward.", references={})
    assert out["source"] == "character" and out["character"] == "zombie" and seen == ["zombie"]
    out = A.animate(rig, "humanoid", "walk_forward", "An ogre walks forward.",
                    sample=lambda spec, prompt, seed: _clip(1.0), references={})
    assert out["source"] == "model" and out["tried"][0]["source"] == "character"
    out = A.animate(rig, "humanoid", "walk_forward", "A zombie walks forward.", character=False,
                    sample=lambda spec, prompt, seed: _clip(1.0), references={})
    assert out["source"] == "model" and seen == ["zombie", "ogre"]


def test_a_sentence_names_its_action_a_walk_in_place_and_a_characters_own_verb() -> None:
    from forge_motion.make_motion import action_of

    assert action_of("The warrior swings a sword.", "humanoid") == "attack_strike"
    assert action_of("The knight walks in place.", "humanoid") == "walk_in_place"
    assert action_of("A cyclops lumbers forward.", "humanoid") == "walk_forward"   # the ogre's verb
    assert action_of("A dragon dives through the air.", "dragon") == "dive"
    assert action_of("Something happens.", "humanoid") is None


def test_the_assets_own_check_refuses_a_clip_and_the_next_source_is_tried(monkeypatch) -> None:
    """An attack swung with the wrong hand (the generator mirrored it; 11 December's live D7 run) is refused, and the
    hand-over itself never mirrors."""
    seen = {}
    monkeypatch.setattr(A, "score", _rule({1.0, 9.0}))

    def variant(recipe, refs, spec, family, rng, on_rig, **kw):
        seen["allow_mirror"] = kw.get("allow_mirror")
        return _clip(9.0), {"reference": "r:x"}

    monkeypatch.setattr(v3, "make_variant", variant)
    monkeypatch.setattr(v3, "accept", lambda recipe, spec, clip, family, params: (True, [], {}))
    refuse_model = lambda spec, clip: "wrong hand" if float(clip.root_translation[0, 0]) == 1.0 else None   # noqa: E731
    out = A.animate(make_rig("humanoid", seed=1), "humanoid", "attack_strike", "A person swings a sword.",
                    sample=lambda spec, prompt, seed: _clip(1.0), references={}, character=False, accept=refuse_model)
    assert out["source"] == "library" and all(t.get("refused") == "wrong hand" for t in out["tried"] if t["source"] == "model")
    assert seen["allow_mirror"] is False


def test_an_action_no_rule_reads_takes_the_librarys_hand_made_clip_over_an_unread_sample(monkeypatch) -> None:
    """11 December: the model's death was handed over unread while the library had a hand-made one."""
    monkeypatch.setattr(A, "score", _rule(set(), unruled={1.0, 9.0}))
    monkeypatch.setattr(v3, "make_variant", lambda recipe, refs, spec, family, rng, on_rig, **kw: (_clip(9.0), {"reference": "r:die"}))
    monkeypatch.setattr(v3, "accept", lambda recipe, spec, clip, family, params: (True, [], {}))
    out = A.animate(make_rig("humanoid", seed=1), "humanoid", "die", "A person collapses and dies.",
                    sample=lambda spec, prompt, seed: _clip(1.0), references={}, character=False)
    assert out["source"] == "library" and out["checked"] is False and out["reference"] == "r:die"


def test_the_studio_walk_is_handed_over_as_an_in_place_loop_with_its_ground_speed(monkeypatch) -> None:
    """Live D7, 11 December: the checked walk kept its travel, so the sprite camera framed the whole path and the
    character came out small and off-centre. The donor clips the sprites were built on are in place; the chain now
    bakes the walk's best loop in place, records its speed, and checks the loop by the in-place rule."""
    from forge_motion import studio_motion as S
    from text2model_forge.articulation.motion import axis_angle_to_quat, quat_multiply

    spec = make_rig("humanoid", seed=8)
    rest = MotionClip.rest(spec)
    frames, fps = 120, 30.0
    t = np.arange(frames) / fps
    swing = axis_angle_to_quat(np.array([1.0, 0.0, 0.0]), 0.4 * np.sin(2 * np.pi * t))      # a 1-second stride
    rotations = np.repeat(rest.rotations, frames, axis=0)
    thigh = next(n for n, j in enumerate(spec.joints) if j.semantic == "thigh_l")
    rotations[:, thigh] = quat_multiply(swing, rotations[:, thigh])
    path = np.repeat(rest.root_translation, frames, axis=0)
    path[:, 1] -= 1.2 * t
    path[:, 0] += 0.02 * np.sin(2 * np.pi * t)
    walk = MotionClip(fps=fps, joint_ids=rest.joint_ids, rotations=rotations, root_translation=path)
    asked = []
    monkeypatch.setattr(S, "score", lambda spec, family, action, clip: asked.append((action, clip.frames))
                        or {"rule": "m1", "pass": True})

    loop, numbers = S.delivered_loop(spec, "walk", "walk_forward", walk)
    assert numbers["action"] == "walk_in_place" and numbers["pass"] is True
    assert abs(numbers["ground_speed_m_s"] - 1.2) < 0.05
    assert np.ptp(loop.root_translation[:, 1]) < 0.05 < 0.3 < np.ptp(walk.root_translation[:, 1])
    assert asked == [("walk_in_place", 2 * loop.frames)]                       # the loop played twice is checked

    _, idle = S.delivered_loop(spec, "idle", "idle", MotionClip(fps=fps, joint_ids=rest.joint_ids, rotations=rotations,
                                                                root_translation=np.repeat(rest.root_translation, frames, 0)))
    assert idle["action"] == "idle" and "ground_speed_m_s" not in idle

    monkeypatch.setattr(S, "score", lambda spec, family, action, clip: {"rule": "m1", "pass": False})
    assert S.delivered_loop(spec, "walk", "walk_forward", walk)[1]["pass"] is False


def test_with_a_critic_every_seed_is_tried_and_its_best_passing_clip_is_taken(monkeypatch) -> None:
    # 21 December: the critic's pick passed 69% where T2's tries disagree; the director took the first that passed.
    monkeypatch.setattr(A, "score", _rule({2.0, 3.0}))
    marked: list = []

    def judge(spec, action, prompt, clips):
        tags = [float(c.root_translation[0, 0]) for c in clips]
        marked.append((action, prompt, tags))
        return [{2.0: 5.0, 3.0: 1.0}.get(tag, 0.0) for tag in tags]          # it likes seed 3 more; it would like seed 1 most

    spec = make_rig("humanoid", seed=1)
    out = A.animate(spec, "humanoid", "run", "A person runs.", sample=lambda spec, prompt, seed: _clip(float(seed)), references={},
                    judge=judge)
    assert (out["seed"], out["checked"], out["picked_by"], out["choices"]) == (3, True, "critic", 2)
    assert marked == [("run", "A person runs.", [2.0, 3.0])]        # only the clips the rule passed: it never revives a failure
    plain = A.animate(spec, "humanoid", "run", "A person runs.", sample=lambda spec, prompt, seed: _clip(float(seed)),
                      references={})
    assert plain["seed"] == 2 and "picked_by" not in plain
    unsure = A.animate(spec, "humanoid", "run", "A person runs.", sample=lambda spec, prompt, seed: _clip(float(seed)),
                       references={}, judge=lambda *a: [float("nan"), float("nan")])
    assert unsure["seed"] == 2                                       # a mark that is not a number decides nothing


def test_where_no_rule_reads_the_action_the_critic_chooses_among_all_tries(monkeypatch) -> None:
    monkeypatch.setattr(A, "score", _rule(set(), unruled={1.0, 2.0, 3.0}))
    monkeypatch.setattr(A, "library_recipes", lambda family, action: [])
    out = A.animate(make_rig("humanoid", seed=1), "humanoid", "dance", "A person dances.",
                    sample=lambda spec, prompt, seed: _clip(float(seed)), references={},
                    judge=lambda spec, action, prompt, clips: [abs(float(c.root_translation[0, 0]) - 2.0) for c in clips])
    assert out["source"] == "model" and out["checked"] is False and out["seed"] == 2


def test_the_director_hands_its_critic_to_every_model_try_and_still_checks_the_joined_clip(monkeypatch) -> None:
    # 21 December: the critic was passed as ``judge``, which hid the function that checks the joined clip; a run with no
    # clip never reached it.
    from forge_motion import direct as D

    spec = make_rig("humanoid", seed=2)
    rest = MotionClip.rest(spec)
    still = MotionClip(fps=30, joint_ids=list(rest.joint_ids), rotations=np.repeat(rest.rotations[:1], 30, axis=0),
                       root_translation=np.repeat(rest.root_translation[:1], 30, axis=0), name="still")
    seen: list = []
    monkeypatch.setattr(D, "animate", lambda *a, **k: (seen.append(k), {"clip": still, "checked": True, "seed": 1})[1])
    monkeypatch.setattr(D, "recipes_holding", lambda *a, **k: [])
    monkeypatch.setattr(D, "captured_rows", lambda: [], raising=False)
    critic = object()
    out = D.direct(spec, [D.Step("idle")], sample=lambda *a: None, references={}, critic=critic)
    assert seen and all(call["judge"] is critic for call in seen)
    assert out["clip"] is not None and out["complete"] and set(out["checks"]) == {"no_glitch", "smooth", "no_penetration"}


def test_the_critic_reads_its_caption_output_unless_told_otherwise(monkeypatch) -> None:
    from types import SimpleNamespace

    from forge_motion import t3_d3

    asked: list = []

    class Critic:
        def __init__(self, run, device):
            self.model = SimpleNamespace(two_outputs=run == "two")

        def __call__(self, items, which, asked=None):
            calls.append((which, asked, [i[2] for i in items]))
            return np.arange(len(items), dtype=np.float32)

    calls = asked
    monkeypatch.setattr(t3_d3, "Scorer", Critic)
    assert t3_d3.critic_judge("two")(None, "jump", "A person jumps.", [1, 2]) == [0.0, 1.0]
    assert t3_d3.critic_judge("one")(None, "jump", "A person jumps.", [1]) == [0.0]
    t3_d3.critic_judge("two", "action")(None, "jump", "A person jumps.", [1, 2])
    assert calls == [("caption", None, ["A person jumps."] * 2), ("clip", None, ["A person jumps."]),
                     ("action", ["jump", "jump"], ["A person jumps."] * 2)]
