"""Exam rules read from posture and travel (reviewer, 21 December): actions that joint paths alone decide and that had no
rule, so nobody had judged them (57 of the coverage exam's 113 cells).

Each rule was written on real training windows and kept only where it accepts at least 85% of the windows of its action and, on
average over the family's other actions, at most 10% of theirs. What counts as the same thing seen by joints is named in
``ALIKE`` and left out of that second number (a fall ends as a death does). The rates are in the training log of 21 December.
No rule here on purpose: actions joints do not tell apart (roar, cast, dance, gesture, breathing fire, a horse's jump from its
lunge, a person's standing up from a crouch), and those with too few real clips to check one on (crawl, a dragon's gallop).

Lengths are in body_scale units. Heights are above the clip's own ground (the 1st percentile of all joints) and are compared
with the rig's rest pose, so one rule serves a tall and a squat body."""
from __future__ import annotations

from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, rest_world
from text2model_forge.learn.curation import profile_d21
from text2model_forge.learn.synth.rigs import body_scale, legs

POSTURE_RULE = "posture-v1"
FEET_UP = 0.04                  # every foot this far above its own low point: off the ground
LOW_ROOT, LOW_ROOT_S = 0.75, 0.2      # a person's hips under this share of their usual height, for so long: sat or crouched
# What joints cannot tell from the action, so passing its rule is no mistake of the rule.
ALIKE: dict[str, tuple[str, ...]] = {
    "die": ("fall", "lie", "sleep"), "fall": ("die",), "lie": ("sleep", "die", "fall"), "sleep": ("lie",), "get_up": ("stand_up",),
    "stand_up": ("get_up", "sit"), "sit": ("crouch", "stand_up", "pick_up", "get_up"), "crouch": ("sit", "stand_up", "pick_up", "get_up"),
    "jog": ("run",), "gallop": ("jump", "trot"), "eat": ("bite",), "idle": (),
    "walk_in_place": (), "strafe": ("dodge", "turn_side"),
}


def _find(spec: ArticulationSpec, *names: str) -> int | None:
    for name in names:
        for n, joint in enumerate(spec.joints):
            if name in (joint.semantic, joint.joint_id):
                return n
    return None


def _longest(mask: np.ndarray) -> int:
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def posture_numbers(spec: ArticulationSpec, clip: MotionClip) -> dict[str, Any]:
    """Heights, stillness, travel and steps of a clip. Heights are shares of the rig's rest height (``*_x``)."""
    scale = body_scale(spec)
    p = joint_positions(clip_world(spec, clip)) / scale
    rest = joint_positions(rest_world(spec)) / scale
    rest = rest[0] if rest.ndim == 3 else rest
    top = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    found = _find(spec, "pelvis", "hips")
    root = top if found is None else found          # not a bone on the floor (22 December)
    fps, k = clip.fps, max(1, int(0.5 * clip.fps))
    # A first bone that is no body part only marks where the character stands. It goes under the floor with the hips, and read as the lowest
    # point it put a person who sits down 30% above the ground: none of eight sits passed on three characters of ten (26 December).
    body = [n for n, joint in enumerate(spec.joints) if joint.parent_id is not None or joint.semantic]
    ground, floor = float(np.percentile(p[:, body, 2], 1)), float(rest[body, 2].min())
    seconds = max(len(p) - 1, 1) / fps

    def share(n: int) -> tuple[np.ndarray, float]:
        height = float(rest[n, 2] - floor)
        return (p[:, n, 2] - ground) / max(height, 0.1), height          # a snake rests on the ground: no height to divide by

    r, rest_root = share(root)
    out: dict[str, Any] = {"root_start_x": float(r[:k].mean()), "root_end_x": float(r[-k:].mean()), "root_med_x": float(np.median(r)),
                           "root_min_x": float(r.min()), "root_max_x": float(r.max()), "rest_root_h": rest_root, "head_start_x": None, "head_end_x": None,
                           "head_med_x": None, "head_min_x": None, "head_down_s": None, "air_s": None, "lifts": None, "fewest_lifts": None, "steps_s": None, "stride_h": None}
    out["root_low_s"] = _longest(r <= LOW_ROOT) / fps
    head = _find(spec, "head", "jaw")
    if head is not None:
        h, _ = share(head)
        out.update(head_start_x=float(h[:k].mean()), head_end_x=float(h[-k:].mean()), head_med_x=float(np.median(h)), head_min_x=float(h.min()),
                   head_down_s=_longest((h <= 0.72) & (r >= 0.75)) / fps)
    relative = p - p[:, root][:, None]
    speed = np.linalg.norm(np.diff(relative, axis=0), axis=-1) * fps if len(p) > 1 else np.zeros((1, p.shape[1]))
    out["move_h_s"], out["move_end_h_s"] = float(speed.mean()), float(speed[-k:].mean())
    path = np.diff(p[:, root, :2], axis=0) * fps if len(p) > 1 else np.zeros((1, 2))
    facing = profile_d21._facing(spec, p)[: len(path), :2]
    left = np.stack([-facing[:, 1], facing[:, 0]], axis=1)
    box = np.ones(max(1, int(0.3 * fps)))
    smooth = np.stack([np.convolve(path[:, a], box / len(box), mode="same") for a in range(2)], axis=1)
    along, across = np.abs((smooth * facing).sum(1)).mean(), np.abs((smooth * left).sum(1)).mean()
    out.update(range_h=float(np.ptp(p[:, root, :2], axis=0).max()), path_h_s=float(np.linalg.norm(smooth, axis=1).mean()),
               forward_h_s=float((smooth * facing).sum(1).mean()), side_share=float(across / max(along + across, 1e-6)), seconds=seconds)
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    feet = [index[leg.effector] for leg in legs(spec)]
    if len(feet) >= 2:
        up = p[:, feet, 2] - np.percentile(p[:, feet, 2], 5, axis=0)
        lifts = [profile_d21._lift_events(up[:, n]) for n in range(len(feet))]
        out.update(air_s=_longest((p[:, feet, 2] - np.percentile(p[:, feet, 2], 5) > FEET_UP).all(axis=1)) / fps, lifts=int(sum(lifts)), fewest_lifts=int(min(lifts)), steps_s=float(np.mean(lifts)) / seconds,
                   stride_h=float(np.median(np.linalg.norm(np.ptp(p[:, feet, :2] - p[:, root, :2][:, None], axis=0), axis=-1))))
    return out


def _ok(n: dict[str, Any], *keys: str) -> bool:
    return all(n.get(key) is not None for key in keys)


RULES: dict[tuple[str, str], Any] = {}


def _rule(families: str, action: str):
    def keep(test):
        for family in families.split():
            RULES[(family, action)] = test
        return test
    return keep


def _stays(n) -> bool:
    """Stands where it stood, still, head and body as high as they were."""
    return (n["range_h"] <= 0.10 and n["root_end_x"] >= 0.75 * n["root_start_x"]
            and (n["head_min_x"] is None or n["head_min_x"] >= 0.85 * n["head_start_x"]))


@_rule("quadruped bird dragon", "idle")
def _idle(n):
    return _stays(n) and n["move_h_s"] <= 0.075 and n["root_med_x"] >= 0.6


@_rule("serpent", "idle")
def _idle_snake(n):                                         # raised or coiled: any height will do
    return _stays(n) and n["move_h_s"] <= 0.05


@_rule("arthropod", "idle")
def _idle_many(n):                                          # its body hangs at any height; what tells is that no leg lifts
    return _stays(n) and n["move_h_s"] <= 0.05


@_rule("humanoid", "die")
def _die(n):
    return _ok(n, "head_end_x") and n["root_start_x"] >= 0.65 and n["root_end_x"] <= 0.52 and n["head_end_x"] <= 0.7 * n["head_start_x"]


@_rule("quadruped bird dragon", "die")
def _die_creature(n):
    return (_ok(n, "head_end_x") and 0.7 <= n["root_start_x"] <= 1.6 and n["root_end_x"] <= 0.75 * n["root_start_x"]
            and n["head_end_x"] <= 0.55 * n["head_start_x"])


@_rule("serpent", "die")
def _die_snake(n):
    return _ok(n, "head_end_x") and n["head_start_x"] >= 2 and n["head_end_x"] <= 0.55 * n["head_start_x"]


@_rule("humanoid", "lie")
def _lie(n):                                                # lying all along, or lying down and staying there
    return _ok(n, "head_end_x") and n["root_end_x"] <= 0.4 and n["head_end_x"] <= 0.35 and n["move_end_h_s"] <= 0.6


@_rule("quadruped", "sleep")
def _sleep(n):
    return _ok(n, "head_med_x") and n["root_med_x"] <= 0.7 and n["head_med_x"] <= 0.6 and n["move_h_s"] <= 0.08 and n["range_h"] <= 0.05


@_rule("humanoid", "get_up")
def _get_up(n):
    return _ok(n, "head_end_x") and n["root_start_x"] <= 0.45 and n["root_end_x"] >= 0.7 and n["head_end_x"] >= 0.7


@_rule("quadruped", "stand_up")
def _stand_up_four(n):
    return _ok(n, "head_end_x") and n["root_start_x"] <= 0.6 * n["root_end_x"] and n["root_end_x"] >= 0.75 and n["head_end_x"] >= 0.75


@_rule("humanoid", "sit")
def _sit(n):
    return _ok(n, "head_min_x") and n["root_low_s"] >= LOW_ROOT_S and n["head_min_x"] >= 0.35 and n["path_h_s"] <= 0.25


@_rule("humanoid", "crouch")
def _crouch(n):
    return _ok(n, "head_min_x") and n["root_low_s"] >= LOW_ROOT_S and n["head_min_x"] >= 0.35 and n["path_h_s"] <= 0.45


@_rule("humanoid", "jog")
def _jog(n):
    return _ok(n, "lifts") and 0.45 <= n["path_h_s"] <= 1.6 and n["lifts"] >= 3 and n["forward_h_s"] > 0.3 and n["root_med_x"] >= 0.8


@_rule("humanoid", "strafe")
def _strafe(n):
    return _ok(n, "lifts") and n["side_share"] >= 0.55 and n["path_h_s"] >= 0.1 and n["lifts"] >= 2 and n["root_med_x"] >= 0.8


@_rule("quadruped", "gallop")
def _gallop(n):
    return _ok(n, "fewest_lifts") and n["forward_h_s"] >= 0.8 and n["fewest_lifts"] >= 2 and n["move_h_s"] >= 0.5


@_rule("quadruped", "eat")
def _eat(n):
    return _ok(n, "head_down_s") and n["head_down_s"] >= 0.3 and n["range_h"] <= 0.25 and n["root_min_x"] >= 0.75 and n["move_h_s"] <= 0.3


@_rule("quadruped bird dragon", "walk_in_place")
def _walk_in_place(n):
    return _ok(n, "steps_s") and n["range_h"] <= 0.2 and n["steps_s"] >= 0.4 and n["fewest_lifts"] >= 1 and n["root_min_x"] >= 0.6


@_rule("arthropod", "walk_in_place")
def _walk_in_place_many(n):
    return _ok(n, "steps_s", "stride_h") and n["range_h"] <= 0.2 and n["steps_s"] >= 0.6 and n["stride_h"] >= 0.21      # thin legs lift in a shake too, and reach 0.20


def posture_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any] | None:
    """The rule for ``action`` on ``clip``, or None when this (family, action) has none here."""
    test = RULES.get((family, action))
    if test is None:
        return None
    n = posture_numbers(spec, clip)
    return {"rule": POSTURE_RULE, "pass": bool(test(n)), "numbers": n}
