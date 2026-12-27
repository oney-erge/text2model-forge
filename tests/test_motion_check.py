"""The measured checks name the fault, the joint and the moment (23 December)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_motion import check as C  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, standing_height  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _walks(spec, frames: int = 90) -> MotionClip:
    clip = MotionClip.rest(spec, frames)
    for n, joint in enumerate(spec.joints):
        name = joint.semantic or ""
        if name.startswith(("thigh", "upper_arm", "calf", "lower_arm")):
            half = np.radians(22.0) * np.sin(np.linspace(0, 6 * np.pi, frames) + (np.pi if name.endswith("_r") else 0)) / 2
            clip.rotations[:, n, 0], clip.rotations[:, n, 3] = np.sin(half), np.cos(half)
    return clip


def _faults(spec, clip) -> dict:
    return {f["fault"]: f for f in C.check(spec, clip)["faults"]}


def test_each_fault_is_named_with_its_joint_and_moment_and_a_sound_clip_has_none() -> None:
    spec = make_rig("humanoid", seed=4)
    names = [j.semantic for j in spec.joints]
    clip = _walks(spec)
    assert not {"stops dead", "jumps", "through the floor"} & set(_faults(spec, clip))
    arm = names.index("lower_arm_l")
    stopped = MotionClip(fps=30, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation)
    stopped.rotations[30:55, arm] = stopped.rotations[30, arm]
    fault = _faults(spec, stopped)["stops dead"]
    assert fault["joint"] == spec.joints[arm].joint_id and abs(fault["from_s"] - 1.0) < 0.07
    thrown = MotionClip(fps=30, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation)
    head = names.index("head")
    thrown.rotations[45, head] = [np.sin(0.8), 0.0, 0.0, np.cos(0.8)]
    fault = _faults(spec, thrown)["jumps"]
    assert fault["joint"] == spec.joints[head].joint_id and abs(fault["from_s"] - 44 / 30) < 0.05
    sunk = MotionClip(fps=30, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation.copy())
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    sunk.rotations[60:, root] = [np.sin(1.2), 0.0, 0.0, np.cos(1.2)]                      # it pitches forward and its head goes into the ground
    sunk.root_translation[60:, 2] -= 0.5 * standing_height(spec)
    assert _faults(spec, sunk)["through the floor"]["from_s"] >= 1.9


def test_a_limb_that_comes_to_rest_and_a_body_that_holds_a_pose_are_no_faults() -> None:
    spec = make_rig("humanoid", seed=4)
    clip = _walks(spec)
    rest = MotionClip(fps=30, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation)
    rest.rotations[50:] = rest.rotations[50]                                             # everything holds: a pose
    assert "stops dead" not in _faults(spec, rest)


def test_a_fall_that_is_cut_off_ends_in_the_middle_and_one_that_lands_does_not() -> None:
    spec = make_rig("humanoid", seed=4)
    height = standing_height(spec)
    for starts, cut_off in ((15, False), (45, True)):                                   # half a second to fall, of a clip of two
        clip = MotionClip.rest(spec, 60)
        clip.root_translation[:, 2] = -0.4 * height * np.clip((np.arange(60) - starts) / 18, 0, 1)
        said = lambda action: "ends in the middle" in {f["fault"] for f in C.check(spec, clip, action)["faults"]}      # noqa: E731, B023
        assert said("die") is cut_off and not said("jump") and not said(None)


def test_the_command_reads_a_characters_own_file(tmp_path, monkeypatch, capsys) -> None:
    from forge_motion import portable
    from forge_motion.own_skeleton import add_animation, load_skeleton
    from test_own_skeleton import _glb

    _glb(tmp_path / "me.glb")
    own = load_skeleton(tmp_path / "me.glb")
    add_animation(own, _walks(own.spec), tmp_path / "moved.glb", name="walk")
    monkeypatch.setattr(sys, "argv", ["forge-motion", "check", "--clip", str(tmp_path / "moved.glb"), "--action", "walk_in_place"])
    portable.main()
    said = json.loads(capsys.readouterr().out)["walk"]
    assert said["action"]["asked"] == "walk_in_place" and "numbers" in said and not {"jumps", "stops dead"} & {f["fault"] for f in said["faults"]}


def test_a_limb_that_is_somewhere_else_in_the_next_frame_is_named_and_a_fast_limb_is_not() -> None:
    """23 December: the foot planting moved a foot a whole stride in one frame in 302 of T2's 1,320 exam clips, and nothing saw it:
    every joint turned less than the 60 degrees that ``jumps`` asks."""
    spec = make_rig("humanoid", seed=4)
    names = [j.semantic for j in spec.joints]
    clip = _walks(spec)
    assert "leaps" not in _faults(spec, clip) and not C.leaps(spec, clip)
    thigh = names.index("thigh_l")
    cut = MotionClip(fps=30, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation)
    half = np.radians(40.0) / 2
    turn = np.array([np.sin(half), 0.0, 0.0, np.cos(half)])
    x, y, z, w = cut.rotations[50:, thigh].T                                     # from frame 50 on the leg is 40 degrees further round
    cut.rotations[50:, thigh] = np.stack([w * turn[0] + x * turn[3], y * turn[3] + z * turn[0], z * turn[3] - y * turn[0], w * turn[3] - x * turn[0]], axis=1)
    faults = _faults(spec, cut)
    assert "jumps" not in faults and abs(faults["leaps"]["from_s"] - 49 / 30) < 0.05
    assert faults["leaps"]["joint"] in {j.joint_id for j in spec.joints if (j.semantic or "").startswith(("calf_l", "foot_l", "toe_l"))}
    fast = MotionClip(fps=30, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation)
    angle = np.radians(40.0) * np.clip((np.arange(clip.frames) - 48) / 4.0, 0.0, 1.0) / 2      # the same turn over four frames: a kick
    x, y, z, w = fast.rotations[:, thigh].T
    s_, c_ = np.sin(angle), np.cos(angle)
    fast.rotations[:, thigh] = np.stack([w * s_ + x * c_, y * c_ + z * s_, z * c_ - y * s_, w * c_ - x * s_], axis=1)
    assert "leaps" not in _faults(spec, fast)


def test_the_try_without_a_fault_is_handed_over_and_not_the_first_that_passes(monkeypatch) -> None:
    from forge_motion import animate as A

    spec = make_rig("humanoid", seed=4)
    clean = _walks(spec)
    thrown = MotionClip(fps=30, joint_ids=clean.joint_ids, rotations=clean.rotations.copy(), root_translation=clean.root_translation)
    thrown.rotations[45, [j.semantic for j in spec.joints].index("head")] = [np.sin(0.8), 0.0, 0.0, np.cos(0.8)]
    monkeypatch.setattr(A, "score", lambda *a, **k: {"pass": True, "rule": "any"})
    tries = {1: thrown, 2: clean, 3: thrown}
    sample = lambda spec, prompt, seed: tries[seed]                                    # noqa: E731
    first = A.animate(spec, "humanoid", "walk_in_place", "A person walks on the spot.", sample=sample, character=False, use_library=False)
    picked = A.animate(spec, "humanoid", "walk_in_place", "A person walks on the spot.", sample=sample, character=False, use_library=False,
                       judge=C.soundest)
    assert first["seed"] == 1 and picked["seed"] == 2 and picked["picked_by"] == "check" and picked["choices"] == 2          # the third is not made


def test_of_the_kicks_without_a_fault_the_one_that_shows_it_is_handed_over(monkeypatch) -> None:
    """26 December: the first of eight kicks was handed over, its foot half a leg up, while others reached the height of the hips."""
    from forge_motion import animate as A

    spec = make_rig("humanoid", seed=4)
    thigh = [j.semantic for j in spec.joints].index("thigh_r")

    def kick(degrees: float) -> MotionClip:
        clip = MotionClip.rest(spec, 90)
        half = np.radians(degrees) * np.sin(np.linspace(0, np.pi, 90)) ** 2 / 2
        clip.rotations[:, thigh, 0], clip.rotations[:, thigh, 3] = np.sin(half), np.cos(half)
        return clip

    monkeypatch.setattr(A, "score", lambda *a, **k: {"pass": True, "rule": "any"})
    monkeypatch.setattr(C, "check", lambda *a, **k: {"faults": []})
    tries = {1: kick(40.0), 2: kick(60.0), 3: kick(100.0), 4: kick(110.0)}

    def picked(prompt: str, seeds: tuple[int, ...]) -> tuple[int, int]:
        got = A.animate(spec, "humanoid", "kick", prompt, sample=lambda spec, prompt, seed: tries[seed], seeds=seeds, character=False,
                        use_library=False, judge=C.soundest)
        return got["seed"], got["choices"]

    assert picked("A person kicks with the right leg.", (1, 2, 3, 4)) == (3, 3)             # clear enough: the fourth is not made
    assert picked("A person kicks with the right leg.", (1, 2)) == (2, 2)                   # none is: the clearest
    assert picked("A person does a low kick.", (1, 2, 3, 4)) == (1, 1)


def test_a_climb_goes_the_way_it_was_asked(monkeypatch) -> None:
    """26 December: "climbs a ladder" came back as a body that sinks to the floor, as three of the eight tries did; no rule reads a climb."""
    from forge_motion import animate as A

    spec = make_rig("humanoid", seed=4)
    leg = sum(np.linalg.norm(joint.translation) for joint in spec.joints if joint.semantic in ("calf_l", "foot_l"))

    def climb(legs: float) -> MotionClip:
        clip = MotionClip.rest(spec, 90)
        clip.root_translation[:, 2] += legs * leg * np.linspace(0, 1, 90) + (0.0 if legs > 0 else -legs * leg)
        return clip

    monkeypatch.setattr(A, "score", lambda *a, **k: {"pass": None, "rule": None})
    monkeypatch.setattr(C, "check", lambda *a, **k: {"faults": []})
    tries = {1: climb(-1.0), 2: climb(0.3), 3: climb(0.9), 4: climb(1.0)}

    def picked(prompt: str) -> int:
        return A.animate(spec, "humanoid", "climb", prompt, sample=lambda spec, prompt, seed: tries[seed], seeds=(1, 2, 3, 4), character=False,
                         use_library=False, judge=C.soundest)["seed"]

    assert picked("A person climbs a ladder.") == 3
    assert picked("A person climbs down.") == 1
    assert C.unclear(spec, "climb", "A person climbs.", tries[1]) == pytest.approx(0.9)               # less than a fault: a broken climb never wins


def test_a_dance_moves_its_feet_and_a_fall_begins_standing(monkeypatch) -> None:
    """26 December: no rule reads a dance, and the stillest of eight tries was handed over; a fall was the first try, which began crouching."""
    from forge_motion import animate as A

    spec = make_rig("humanoid", seed=4)
    parts = [joint.semantic for joint in spec.joints]
    leg = sum(np.linalg.norm(joint.translation) for joint in spec.joints if joint.semantic in ("calf_l", "foot_l"))
    monkeypatch.setattr(A, "score", lambda *a, **k: {"pass": None, "rule": None})
    monkeypatch.setattr(C, "check", lambda *a, **k: {"faults": []})

    def dance(legs: float) -> MotionClip:
        clip = MotionClip.rest(spec, 120)
        clip.root_translation[:, 0] += legs * leg / 4 * np.sin(np.linspace(0, 2 * np.pi, 120))                   # there and back: four times that far
        return clip

    def fall(bent: float) -> MotionClip:
        clip = MotionClip.rest(spec, 90)
        for part, degrees in (("thigh", bent), ("calf", -2 * bent)):
            for side in "lr":
                half = np.radians(degrees) / 2
                clip.rotations[:, parts.index(f"{part}_{side}"), 0], clip.rotations[:, parts.index(f"{part}_{side}"), 3] = np.sin(half), np.cos(half)
        return clip

    def picked(action: str, prompt: str, tries: dict) -> int:
        return A.animate(spec, "humanoid", action, prompt, sample=lambda spec, prompt, seed: tries[seed], seeds=tuple(tries), character=False,
                         use_library=False, judge=C.soundest)["seed"]

    dances, falls = {1: dance(0.2), 2: dance(1.0), 3: dance(2.4), 4: dance(5.0)}, {1: fall(45.0), 2: fall(35.0), 3: fall(0.0)}
    assert picked("dance", "A person dances.", dances) == 3
    assert picked("dance", "A person dances slowly.", dances) == 1                            # asked to be still: left alone
    assert picked("fall", "A person falls down.", falls) == 3
    assert picked("die", "A person kneels and dies.", falls) == 1


def test_a_wave_keeps_one_hand_up_and_away_from_the_other() -> None:
    """26 December: the wave handed over held both hands together at the chest for 1.3 of its 4 seconds; another of the eight waved for 2.4."""
    spec = make_rig("humanoid", seed=4)
    parts = [joint.semantic for joint in spec.joints]

    def wave(up: int, other: int = 0) -> MotionClip:
        """The right arm swung up over the head for ``up`` of 120 frames, the left one with it for ``other`` of them."""
        clip = MotionClip.rest(spec, 120)
        for side, frames in (("r", up), ("l", other)):
            clip.rotations[:frames, parts.index(f"upper_arm_{side}")] = [1.0, 0.0, 0.0, 0.0]          # half a turn about the character's own side
        return clip

    said = lambda clip, action="wave": C.unclear(spec, action, "A person waves.", clip)          # noqa: E731
    assert said(wave(90)) == 0.0 and said(wave(0)) == pytest.approx(0.9)
    assert 0.0 < said(wave(30)) < said(wave(10)) < 0.9
    assert said(wave(0), "gesture") == 0.0
    tries = [wave(20), wave(90)]
    faults = C.soundest(spec, "wave", "A person waves.", tries)
    assert faults.index(min(faults)) == 1


def test_the_floor_is_not_asked_of_an_action_in_the_air() -> None:
    """23 December: a flying bird's wing tips and its beak in a dive were under "the ground its feet stand on" in 17 of 18 clips."""
    spec = make_rig("humanoid", seed=4)
    clip = _walks(spec)
    sunk = MotionClip(fps=30, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation.copy())
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    sunk.rotations[60:, root] = [np.sin(1.2), 0.0, 0.0, np.cos(1.2)]
    sunk.root_translation[60:, 2] -= 0.5 * standing_height(spec)
    named = lambda action: {f["fault"] for f in C.check(spec, sunk, action)["faults"]}          # noqa: E731
    assert "through the floor" in named(None) and "through the floor" in named("walk_forward")
    assert "through the floor" not in named("dive") and "through the floor" not in named("swim")


def test_who_is_asked_to_kneel_on_one_knee_keeps_the_other_up() -> None:
    """26 December: a knight asked to kneel on one knee was handed over on both, though others of its eight tries did as asked."""
    spec = make_rig("humanoid", seed=4)
    at = {joint.semantic: n for n, joint in reversed(list(enumerate(spec.joints)))}

    def kneeling(raised: bool) -> MotionClip:
        clip = MotionClip.rest(spec, 30)
        for side in "lr":
            up = raised and side == "l"
            for bone, degrees in (("thigh", -90.0 if up else 0.0), ("calf", 90.0)):
                clip.rotations[:, at[f"{bone}_{side}"]] = [np.sin(np.radians(degrees) / 2), 0.0, 0.0, np.cos(np.radians(degrees) / 2)]
        return clip

    said = "A person kneels down on one knee."
    assert C.unclear(spec, "crouch", said, kneeling(True)) == pytest.approx(0.0)
    assert C.unclear(spec, "crouch", said, kneeling(False)) == pytest.approx(0.9)                # less than a fault, as for the others
    assert C.unclear(spec, "crouch", "A person crouches.", kneeling(False)) == 0.0
    assert C.soundest(spec, "crouch", said, [kneeling(False), kneeling(True)])[1] < C.soundest(spec, "crouch", said, [kneeling(False), kneeling(True)])[0]


def test_who_turns_around_ends_up_facing_back() -> None:
    """26 December: the woman's "turns around" was handed over at 144 degrees, though another of her tries made 198."""
    spec = make_rig("humanoid", seed=4)
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)

    def turned(degrees: float) -> MotionClip:
        clip = MotionClip.rest(spec, 60)
        half = np.radians(np.linspace(0, degrees, 60)) / 2
        clip.rotations[:, root] = np.stack([np.zeros(60), np.zeros(60), np.sin(half), np.cos(half)], axis=1)
        return clip

    said = "A person turns around, turning left."
    assert C.unclear(spec, "turn", said, turned(185)) == 0.0 and C.unclear(spec, "turn", said, turned(-185)) == 0.0
    assert C.unclear(spec, "turn", said, turned(0)) == pytest.approx(0.9)
    assert 0.0 < C.unclear(spec, "turn", said, turned(140)) < C.unclear(spec, "turn", said, turned(90))
    assert C.unclear(spec, "turn", said, turned(290)) > C.unclear(spec, "turn", said, turned(140))            # spun on past it
    assert C.unclear(spec, "turn", "A person turns to the left.", turned(90)) == 0.0
