"""The exam's rules for every family (``docs/plan.md``, "Exam for non-humanoid families"; D5 exam set).

    python -m forge_motion.exam_rules --clips DIR [--exam-set EXAM_SET_DIR]

``score`` gives one verdict per (rig, action, clip), using rules that are already decided. Nothing here sets a
threshold:

* humanoid ``walk_forward``, ``walk_in_place`` and ``idle``: ``exam.measure`` and ``exam.passes``, M1's rules
  (data-curation-plan 7.5);
* the six creature actions the reviewer ruled on 6 December (``CREATURE_RULES``: trot, sit, slither, glide, dive,
  land; rules ``creature-v2`` and ``land-v2``, thresholds in docs/plan.md "Exam rules for creature actions"): measured here;
* a creature's turn and any body's hit reaction (``turn_rule``, ``hit_rule``; rule names ``creature-turn-v1`` and
  ``hit-v1``, ruled 8 December in docs/data-curation-plan.md 11D, measured on hand-made clips): measured here;
* the humanoid jump, fall, turn and wave (``HUMANOID_RULES``, rule name ``humanoid-v1``, ruled 6 December;
  docs/plan.md "Exam rules for the remaining humanoid actions"): measured here;
* any action with a D2.1 measurement rule (walk forward or backward, run, flap, take-off and the strikes,
  ``profile_d21.rule_passes``, ruled 5 December): the D2.1 rule on the clip;
* any other action (sit, dance, crouch, ...): **no exam rule yet**. ``pass`` is None and the owner's look
  decides. As information only, ``d6_action_check`` carries the D6 code judge's ``action`` check
  (reviewer-confirmed for synthetic data) for the reviewer to adopt or replace.

``run_exam_set`` scores every clip a sampler made for the D5 exam set (rigs, prompts per family, seeds). It serves the
UniMate baseline now and T2 v2 (M4) later, and writes ``exam_rules.json`` and a page.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, rest_world
from text2model_forge.learn.curation import profile_d21
from text2model_forge.learn.synth.judge import JudgeLimits, judge
from text2model_forge.learn.synth.rigs import body_scale, legs

M1_ACTIONS = ("walk_forward", "walk_in_place", "idle")     # exam.passes has humanoid rules for these
IN_PLACE_ACTIONS = {"walk_in_place", "idle", "sit", "bite", "attack_strike", "attack_thrust", "punch", "kick", "wave",
                    "turn", "roar", "tail_swing", "strike", "glide", "fly_flap"}


# --------------------------------------------------------------------------- creature rules (reviewer, 6 December)
# First values from docs/plan.md "Exam rules for creature actions", measured there on engine-made positive and
# negative clips and on the 51 accepted pilot trots re-made with the fixed leg limits. Lengths in body_scale units.
CREATURE_RULES: dict[str, tuple[str, ...]] = {
    "trot": ("quadruped", "dragon"), "sit": ("quadruped", "dragon"), "slither": ("serpent",),
    "glide": ("bird", "dragon"), "dive": ("bird", "dragon"), "land": ("bird", "dragon"),
}
# creature-v2 (reviewer, 7 December): glide reads the wing's sideways reach, not its span against the rest pose. The
# 2x-rest-span test assumed folded rest wings; the dragon template rests with open wings, so a real glide reached only
# 1.1-1.4x (t2-motion-data-v2.1/../d6-v3/extension.py).
CREATURE_RULE = "creature-v2"
LAND_RULE = "land-v2"
TROT_DIAGONAL_MIN, TROT_SAME_SIDE_MAX = 0.4, 0.3            # foot-height correlation of diagonal / same-side pairs
SIT_DROP_MIN, SIT_CHEST_ABOVE_MIN, SIT_RANGE_MAX = 0.25, 0.2, 0.10
SLITHER_WAVE_MIN = 0.03                                     # median lateral spine wave
GLIDE_AIRBORNE_MIN, GLIDE_REACH_MIN, GLIDE_FORWARD_MIN = 0.5, 0.8, 0.5   # reach: tip's sideways distance / wing length
DIVE_FALL_MIN, DIVE_FORWARD_MIN, DIVE_FEET_MIN = 1.0, 0.5, 0.1
LAND_FALL_MIN, LAND_FEET_MAX = 0.5, 0.05
LAND_PENETRATION_H = JudgeLimits().penetration_h
LAND_PENETRATION_FRAMES = JudgeLimits().penetration_frames
WING_TIPS = (("wing_tip_l", "wing_tip_r"), ("wing_digit_1_02_l", "wing_digit_1_02_r"), ("wing_hand_l", "wing_hand_r"))

# --------------------------------------------------------------------------- humanoid rules (reviewer, night of 6 December)
# docs/plan.md "Exam rules for the remaining humanoid actions": measured on captioned D2.1 takes and on other motion
# (t2-motion-data-v2.1/review/exam_rules/). Lengths in body_scale units; the ground is the feet's 5th-percentile height.
HUMANOID_RULES = ("jump", "fall", "turn", "wave")
HUMANOID_RULE = "humanoid-v1"
JUMP_FEET_UP, JUMP_AIR_S, JUMP_RISE_MIN, JUMP_END_MAX = 0.05, 0.2, 0.05, 0.1    # both feet up; root rises; lands
FALL_DROP_MIN, FALL_HEAD_MAX = 0.3, 0.5                                          # root drops; head ends low
TURN_MIN_DEG, TURN_RANGE_MAX = 135.0, 0.5                                        # "turns around", in place, stepping
WAVE_RAISED_S, WAVE_SWINGS_MIN, WAVE_SWING, WAVE_RANGE_MAX = 0.5, 2, 0.04, 0.5


# --------------------------------------------------------------------------- turn and hit (reviewer, 8 December)
# docs/data-curation-plan.md 11D, measured on hand-made clips (d6-v3-fills/review/rule_features.json). A creature's turn
# is read from its root's yaw (a creature walks its turn, so it may travel); a hit is a single sharp jolt of the head
# against the root that settles back. Lengths in body_scale units.
TURN_RULE, HIT_RULE = "creature-turn-v1", "hit-v1"
CREATURE_TURN_MIN_DEG, CREATURE_TURN_RANGE_MAX = 60.0, 2.0
HIT_JOLT_RATIO_MIN, HIT_JOLT_SPEED_MIN, HIT_SETTLE_MAX, HIT_AWAY_S = 20.0, 0.25, 0.05, 0.12
TURN_FAMILIES = ("quadruped", "bird", "dragon", "serpent", "arthropod", "marine", "kaiju", "floating")


def turn_hit_numbers(spec: ArticulationSpec, clip: MotionClip) -> dict[str, Any]:
    """Root yaw change (median of the first and last 0.3 s), root range, and the head's jolt against the root."""
    from text2model_forge.articulation.motion import quat_to_matrix

    p = joint_positions(clip_world(spec, clip)) / body_scale(spec)
    fps = clip.fps
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    forward = quat_to_matrix(clip.rotations[:, root]) @ np.array([0.0, -1.0, 0.0])
    yaw = np.unwrap(np.arctan2(forward[:, 0], -forward[:, 1]))
    k = max(2, int(0.3 * fps))
    out: dict[str, Any] = {"turn_deg": float(abs(math.degrees(np.median(yaw[-k:]) - np.median(yaw[:k])))),
                           "root_range_h": float(np.ptp(p[:, root, :2], axis=0).max()),
                           "jolt_ratio": None, "jolt_speed_h_s": None, "settle_h": None, "away_s": None}
    head = _find(spec, "head")
    if head is not None and len(p) > 2:
        rel = p[:, head] - p[:, root]
        speed = np.linalg.norm(np.diff(rel, axis=0), axis=1) * fps
        out["jolt_speed_h_s"] = float(speed.max())
        out["jolt_ratio"] = float(min(speed.max() / max(float(np.median(speed)), 1e-6), 1e6))
        out["settle_h"] = float(np.linalg.norm(rel[-1] - rel[0]))
        # How long the head stays away: a fault of two frames is no flinch (22 December).
        away = np.linalg.norm(rel - np.median(rel, axis=0), axis=1)
        out["away_s"] = float(_longest(away >= 0.4 * max(float(away.max()), 1e-9)) / fps)
    return out


def turn_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any] | None:
    """A creature's turn: its heading changes by 60 degrees or more within 2 body heights of ground. Hand-made walks,
    roars and bites: 0 pass; idles 8 of 324, hits 7 of 203 (they spin a little)."""
    if action != "turn" or family not in TURN_FAMILIES:
        return None
    n = {**turn_hit_numbers(spec, clip), **step_numbers(spec, clip)}
    legs_or_body = n["lifts"] >= TURN_LIFTS_MIN if n["lifts"] is not None else n["bend_h"] >= TURN_BEND_MIN_H
    ok = n["turn_deg"] >= CREATURE_TURN_MIN_DEG and n["root_range_h"] <= CREATURE_TURN_RANGE_MAX and legs_or_body
    return {"rule": TURN_RULE, "pass": bool(ok), "numbers": _plain(n)}


def hit_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any] | None:
    """A hit reaction, any body: the head jolts at 20 times its median speed or more, at least 0.25 h/s, and settles
    back within 0.05 h. Hand-made hits pass 202 of 203 (creatures) and 11 of 11 (people); idles, walks and roars 0.
    A bite or a punch is also one sharp jolt and passes too: this rule cannot tell them from a hit."""
    if action != "hit_react":
        return None
    n = turn_hit_numbers(spec, clip)
    ok = (n["jolt_ratio"] is not None and n["jolt_ratio"] >= HIT_JOLT_RATIO_MIN
          and n["jolt_speed_h_s"] >= HIT_JOLT_SPEED_MIN and n["settle_h"] <= HIT_SETTLE_MAX and n["away_s"] >= HIT_AWAY_S)
    return {"rule": HIT_RULE, "pass": bool(ok), "numbers": _plain(n)}


def _find(spec: ArticulationSpec, *names: str) -> int | None:
    """Index of the first joint whose semantic or id is one of ``names``."""
    for name in names:
        for n, joint in enumerate(spec.joints):
            if name in (joint.semantic, joint.joint_id):
                return n
    return None


def body_root(spec: ArticulationSpec) -> int:
    """The pelvis, else the root joint. Many artists' skeletons have a root bone on the floor: read there, a person on the
    65-joint mannequin sat and crouched without moving (22 December)."""
    found = _find(spec, "pelvis", "hips")
    return next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None) if found is None else found


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    scale = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / scale) if scale > 1e-12 else 0.0


def _gait_rhythm(spec: ArticulationSpec, p: np.ndarray) -> dict[str, float] | None:
    """Mean foot-height correlation of the diagonal pairs (LF-RH, RF-LH) and of the same-side pairs."""
    feet = {key: _find(spec, f"{end}_foot_{side}") for key, (end, side) in
            {"LF": ("front", "l"), "RF": ("front", "r"), "LH": ("back", "l"), "RH": ("back", "r")}.items()}
    if any(index is None for index in feet.values()):
        return None
    z = {key: p[:, index, 2] for key, index in feet.items()}
    return {"diagonal_corr": (_correlation(z["LF"], z["RH"]) + _correlation(z["RF"], z["LH"])) / 2,
            "same_side_corr": (_correlation(z["LF"], z["LH"]) + _correlation(z["RF"], z["RH"])) / 2}


def _lateral_wave(spec: ArticulationSpec, p: np.ndarray) -> float | None:
    """Median over frames of the spine's largest sideways deviation from the body's own mean line.

    Sideways is perpendicular (in the ground plane) to the chord from the first spine joint to the last, so the
    number does not depend on which way the animal heads."""
    spine = [n for n, joint in enumerate(spec.joints) if str(joint.semantic or joint.joint_id).startswith("spine_")]
    if len(spine) < 4:
        return None
    waves = []
    for frame in p[:, spine, :2]:
        chord = frame[-1] - frame[0]
        length = float(np.linalg.norm(chord))
        if length < 1e-6:
            continue
        side = np.array([-chord[1], chord[0]]) / length
        offsets = frame @ side
        waves.append(float(np.abs(offsets - offsets.mean()).max()))
    return float(np.median(waves)) if waves else None


def _foot_clearance(spec: ArticulationSpec, p: np.ndarray, ground: float) -> np.ndarray | None:
    """Height of the lowest foot or toe at every frame above the supplied floor."""
    # Toes by any name with "toe" in it: the templates call them front_toe_l / back_toe_l (reviewer, 7 December: a
    # startswith("toe_") test missed them, so the foot read 0.05 above a toe-level floor and failed every landing).
    feet = [n for n, joint in enumerate(spec.joints) if "toe" in (joint.semantic or "")]
    indices = {joint.joint_id: i for i, joint in enumerate(spec.joints)}
    feet.extend(indices[leg.effector] for leg in legs(spec))
    return p[:, feet, 2].min(axis=1) - ground if feet else None


def creature_numbers(spec: ArticulationSpec, clip: MotionClip, *, world_floor: bool = False) -> dict[str, Any]:
    """Every measurement the six creature rules read, in body_scale units (None where the rig lacks the joints)."""
    h = body_scale(spec)
    p = joint_positions(clip_world(spec, clip)) / h
    rest = joint_positions(rest_world(spec)) / h
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    pelvis, chest = _find(spec, "pelvis") or root, _find(spec, "chest")
    m = profile_d21.measure(spec, p * h, h, clip.fps)
    out: dict[str, Any] = {"d_f_h": m["d_f_h"], "in_place": bool(m["in_place"]), "wing_stroke_h": m["wing_stroke_h"],
                           "root_range_h": m["root_range_h"], "fall_h": float(p[0, root, 2] - p[-1, root, 2]),
                           "root_lift_min_h": float(p[:, root, 2].min() - rest[root, 2])}
    out.update(_gait_rhythm(spec, p) or {})
    out["pelvis_drop_h"] = float(p[0, pelvis, 2] - p[-1, pelvis, 2])
    out["chest_above_pelvis_h"] = float(p[-1, chest, 2] - p[-1, pelvis, 2]) if chest is not None else None
    out["lateral_wave_h"] = _lateral_wave(spec, p)
    tips = next(((_find(spec, a), _find(spec, b)) for a, b in WING_TIPS if _find(spec, a) is not None and _find(spec, b) is not None), None)
    if tips is not None:
        span = np.linalg.norm(p[:, tips[0]] - p[:, tips[1]], axis=1).mean()
        rest_span = float(np.linalg.norm(rest[tips[0]] - rest[tips[1]]))
        out["span_ratio"] = float(span / rest_span) if rest_span > 1e-9 else None
    else:
        out["span_ratio"] = None
    out["wing_reach"] = _wing_reach(spec, p)
    # Landing tracks use the same z=0 world floor before and after the training cache moves the bind pose.
    ground = 0.0 if world_floor else float(rest[:, 2].min())
    clearance = _foot_clearance(spec, p, ground)
    out["feet_end_h"] = float(clearance[-1]) if clearance is not None else None
    out["feet_min_h"] = float(clearance.min()) if clearance is not None else None
    out["feet_penetration_fraction"] = (float((clearance < -LAND_PENETRATION_H).mean())
                                        if clearance is not None else None)
    return out


def _wing_chain(spec: ArticulationSpec, side: str) -> list[int] | None:
    """Indices from the wing's upper arm to its farthest tip (the longest branch), or None without a wing."""
    index = {j.joint_id: n for n, j in enumerate(spec.joints)}
    group = [j for j in spec.joints if (j.group or "") == f"wing_{side}"]
    if not group:
        return None
    start = next((j.joint_id for j in group if j.semantic == f"wing_upper_{side}"), group[0].joint_id)
    children = spec.children()

    def depth(joint: str) -> int:
        return 1 + max((depth(c) for c in children.get(joint, [])), default=0)

    chain = [start]
    while children.get(chain[-1]):
        chain.append(max(children[chain[-1]], key=depth))
    return [index[j] for j in chain] if len(chain) > 1 else None


def _wing_reach(spec: ArticulationSpec, p: np.ndarray) -> float | None:
    """The smaller wing's mean sideways reach: |x of tip - x of upper arm| / the chain's length (rigs face -Y).

    Spread wings reach 0.86-0.91; folded wings 0.0 (a bird's lie along its body) to 0.66 (a walking dragon's)."""
    values = []
    for side in ("l", "r"):
        chain = _wing_chain(spec, side)
        if chain is None:
            return None
        length = sum(float(np.linalg.norm(p[0, chain[k + 1]] - p[0, chain[k]])) for k in range(len(chain) - 1))
        values.append(float(np.abs(p[:, chain[-1], 0] - p[:, chain[0], 0]).mean() / max(length, 1e-9)))
    return min(values)


def creature_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any] | None:
    """The reviewer's creature rule for ``action`` on ``clip``, or None when this (family, action) has none."""
    if family not in CREATURE_RULES.get(action, ()):
        return None
    n = creature_numbers(spec, clip, world_floor=action == "land")
    forward = n["d_f_h"]

    def have(*keys: str) -> bool:
        return all(n.get(key) is not None for key in keys)

    if action == "trot":
        ok = (have("diagonal_corr", "same_side_corr") and (forward >= profile_d21.FORWARD_DF_H or n["in_place"])
              and n["diagonal_corr"] >= TROT_DIAGONAL_MIN and n["same_side_corr"] <= TROT_SAME_SIDE_MAX)
    elif action == "sit":
        ok = (have("chest_above_pelvis_h") and n["pelvis_drop_h"] >= SIT_DROP_MIN
              and n["chest_above_pelvis_h"] >= SIT_CHEST_ABOVE_MIN and n["root_range_h"] <= SIT_RANGE_MAX)
    elif action == "slither":
        ok = have("lateral_wave_h") and forward >= profile_d21.FORWARD_DF_H and n["lateral_wave_h"] >= SLITHER_WAVE_MIN
    elif action == "glide":
        ok = (have("wing_reach") and n["root_lift_min_h"] >= GLIDE_AIRBORNE_MIN and n["wing_reach"] >= GLIDE_REACH_MIN
              and n["wing_stroke_h"] < profile_d21.FLAP_H and forward >= GLIDE_FORWARD_MIN)
    elif action == "dive":
        ok = have("feet_end_h") and n["fall_h"] >= DIVE_FALL_MIN and forward >= DIVE_FORWARD_MIN and n["feet_end_h"] >= DIVE_FEET_MIN
    else:  # land
        ok = (have("feet_end_h", "feet_penetration_fraction") and n["fall_h"] >= LAND_FALL_MIN
              and -LAND_PENETRATION_H <= n["feet_end_h"] <= LAND_FEET_MAX
              and n["feet_penetration_fraction"] <= LAND_PENETRATION_FRAMES)
    return {"rule": LAND_RULE if action == "land" else CREATURE_RULE, "pass": bool(ok), "numbers": _plain(n)}


def _longest(mask: np.ndarray) -> int:
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def _side_swings(x: np.ndarray, raised: np.ndarray) -> int:
    """Direction reversals of ``x`` by at least ``WAVE_SWING``, counted only while the hand is raised."""
    smooth = np.convolve(np.pad(x, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    swings, anchor, direction = 0, smooth[0], 0
    for value, up in zip(smooth[1:], raised[1:]):
        if not up:
            anchor, direction = value, 0
        elif direction >= 0 and value - anchor <= -WAVE_SWING:
            swings, direction, anchor = swings + (direction == 1), -1, value
        elif direction <= 0 and value - anchor >= WAVE_SWING:
            swings, direction, anchor = swings + (direction == -1), 1, value
        elif (direction == 1 and value > anchor) or (direction == -1 and value < anchor):
            anchor = value
    return int(swings)


def humanoid_numbers(spec: ArticulationSpec, clip: MotionClip) -> dict[str, Any]:
    """What the humanoid rules measure on a clip: None where the rig lacks the joints."""
    p = joint_positions(clip_world(spec, clip)) / body_scale(spec)
    root = body_root(spec)
    fps = clip.fps
    feet = [i for i in (_find(spec, "foot_l"), _find(spec, "foot_r")) if i is not None]
    ground = float(np.percentile(p[:, feet, 2], 5)) if feet else 0.0
    k = max(1, int(0.5 * fps))
    root_z = p[:, root, 2]
    facing = profile_d21._facing(spec, p)
    heading = np.degrees(np.unwrap(np.arctan2(facing[:, 1], facing[:, 0])))
    out: dict[str, Any] = {
        "root_rise_h": float(root_z.max() - np.median(root_z)),
        "root_drop_h": float(np.median(root_z[:k]) - np.median(root_z[-k:])),
        "turn_deg": float(abs(heading[-1] - heading[0])),
        "root_range_h": float(np.ptp(p[:, root, :2], axis=0).max()),
        "air_s": None, "foot_lifts": None, "head_end_h": None, "hand_raised_s": None, "wave_swings": None,
    }
    if len(feet) == 2:
        out["air_s"] = _longest((p[:, feet, 2] - ground > JUMP_FEET_UP).all(axis=1)) / fps
        rise = p[:, feet, 2] - np.percentile(p[:, feet, 2], 5, axis=0)
        out["foot_lifts"] = int(sum(profile_d21._lift_events(rise[:, n]) for n in range(2)))
    head = _find(spec, "head")
    if head is not None and feet:
        out["head_end_h"] = float(np.median(p[-k:, head, 2]) - ground)
    left = np.stack([-facing[:, 1], facing[:, 0]], axis=1)
    for side in ("l", "r"):
        hand, shoulder = _find(spec, f"hand_{side}"), _find(spec, f"upper_arm_{side}")
        if hand is None or shoulder is None:
            continue
        raised = p[:, hand, 2] > p[:, shoulder, 2]
        raised_s = _longest(raised) / fps
        swings = _side_swings(((p[:, hand, :2] - p[:, root, :2]) * left).sum(axis=1), raised)
        # The hand that waves best: raised long enough first, then the most swings.
        if out["hand_raised_s"] is None or (raised_s >= WAVE_RAISED_S, swings, raised_s) > (
                out["hand_raised_s"] >= WAVE_RAISED_S, out["wave_swings"], out["hand_raised_s"]):
            out["hand_raised_s"], out["wave_swings"] = raised_s, swings
    return out


# --------------------------------------------------------------------------- weapon swing (reviewer, 16 December)
# Before this, "A person swings a weapon down." was judged by D2.1's strike rule: any hand, foot, head or tail at 1.5 h/s in
# the world. A walking or running body carries its hands at that speed by travelling, so on a sample of the release's person
# windows it passed 75% of walks, 98% of runs and 66% of waves. Now: one hand at 1.5 h/s or more against the hips (mean of 5
# frames), and the clip is not a wave (the wave rule above). On 100 windows per action: weapon swings 87%, walks 3%, runs
# 11%, waves 0%, idles 0%. The swings it misses are slow two-handed axe and staff swings (0.8-1.5 h/s). It cannot tell a swing
# from a punch, a throw or a spell, which are as fast (79-93% pass): it says the arm struck, not with what.
STRIKE_RULE = "strike-v1"
STRIKE_HAND_SPEED_H_S = 1.5


def strike_numbers(spec: ArticulationSpec, clip: MotionClip) -> dict[str, Any]:
    """The fastest hand's speed against the hips, body heights a second (None without hands)."""
    p = joint_positions(clip_world(spec, clip)) / body_scale(spec)
    root = body_root(spec)
    box = np.ones(5) / 5
    fastest = None
    for side in ("l", "r"):
        hand = _find(spec, f"hand_{side}")
        if hand is None or len(p) < 7:
            continue
        rel = np.stack([np.convolve(p[:, hand, a] - p[:, root, a], box, mode="valid") for a in range(3)], axis=1)
        speed = float(np.linalg.norm(np.diff(rel, axis=0), axis=1).max() * clip.fps)
        fastest = speed if fastest is None else max(fastest, speed)
    return {"hand_speed_h_s": fastest}


def strike_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any] | None:
    """A person's weapon swing (``attack_strike``): a fast hand that is not waving. None for other cases."""
    if family != "humanoid" or action != "attack_strike":
        return None
    n = strike_numbers(spec, clip)
    waving = humanoid_rule(spec, family, "wave", clip)
    n.update(waving_too=bool(waving["pass"]))
    ok = n["hand_speed_h_s"] is not None and n["hand_speed_h_s"] >= STRIKE_HAND_SPEED_H_S and not n["waving_too"]
    return {"rule": STRIKE_RULE, "pass": bool(ok), "numbers": _plain(n)}


# --------------------------------------------------------------------------- four-legged bite (reviewer, 16 December)
# "A four-legged animal lunges and bites." was judged by the same any-end-in-the-world rule, which passed 98% of walks, 99% of
# trots and 100% of gallops in the release's own quadruped windows. Now: the head (or jaw) moves at 1.0 h/s or more against the
# hips (mean of 5 frames), the body stays within 0.8 h, and the hips drop less than 0.15 h (the first and last 0.5 s). On 80
# windows per action: bites 100%, walks, trots, idles 0%, gallops, turns and deaths 1%. Eating, roaring and flinching are fast
# head movements in place too and pass 61-76%: the rule says the head struck, not that it bit.
BITE_RULE = "bite-v1"
BITE_HEAD_SPEED_H_S, BITE_TRAVEL_MAX_H, BITE_HIP_DROP_MAX_H = 1.0, 0.8, 0.15


def bite_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any] | None:
    """A four-legged animal's bite: a fast head, a body that stays put and does not go down. None for other cases."""
    if family != "quadruped" or action != "bite":
        return None
    p = joint_positions(clip_world(spec, clip)) / body_scale(spec)
    root = body_root(spec)
    head = _find(spec, "jaw", "head")
    k = max(1, int(0.5 * clip.fps))
    n: dict[str, Any] = {"head_speed_h_s": None, "travel_h": float(np.ptp(p[:, root, :2], axis=0).max()),
                         "hip_drop_h": float(np.median(p[:k, root, 2]) - np.median(p[-k:, root, 2]))}
    if head is not None and len(p) >= 7:
        box = np.ones(5) / 5
        rel = np.stack([np.convolve(p[:, head, a] - p[:, root, a], box, mode="valid") for a in range(3)], axis=1)
        n["head_speed_h_s"] = float(np.linalg.norm(np.diff(rel, axis=0), axis=1).max() * clip.fps)
    n["stands_out"] = reach_numbers(spec, clip, "head")["stands_out"]
    ok = (n["head_speed_h_s"] is not None and n["head_speed_h_s"] >= BITE_HEAD_SPEED_H_S and n["travel_h"] <= BITE_TRAVEL_MAX_H
          and n["stands_out"] is not None and n["stands_out"] >= STANDS_OUT_MIN
          and n["hip_drop_h"] < BITE_HIP_DROP_MAX_H)
    return {"rule": BITE_RULE, "pass": bool(ok), "numbers": _plain(n)}


# --------------------------------------------------------------------------- every other strike (reviewer, 22 December)
# Thrust, punch, claw, kick, tail swing, a snake's strike and the other bites were still judged by D2.1's rule: any hand, foot,
# head or tail at 1.5 h/s in the world in one frame. One degree of noise a frame passes that. Now the limb that does it, against
# the hips, on a mean of 5 frames: its top speed, and how far it gets in 0.4 s, on a body that stays put. The limits lie under the
# 10th percentile of 40 real windows of the action (the table is in the training log of 22 December). A many-legged body's bite
# has no rule now: its head hardly moves against its body.
REACH_RULE = "reach-v1"
REACH_S, REACH_TRAVEL_MAX_H = 0.4, 0.8
REACHES: dict[tuple[str, str], tuple[str, float, float]] = {          # (family, action): which ends, h/s, h
    ("humanoid", "attack_thrust"): ("hand", 1.1, 0.22), ("humanoid", "punch"): ("hand", 1.5, 0.30),
    ("humanoid", "claw"): ("hand", 1.5, 0.30), ("humanoid", "kick"): ("foot", 1.5, 0.40),
    ("quadruped", "claw"): ("foot", 1.0, 0.20), ("dragon", "claw"): ("foot", 1.0, 0.20), ("bird", "claw"): ("foot", 1.0, 0.20),
    ("quadruped", "tail_swing"): ("tail", 1.3, 0.35), ("dragon", "tail_swing"): ("tail", 1.3, 0.35),
    ("dragon", "bite"): ("head", 1.0, 0.15), ("bird", "bite"): ("head", 0.8, 0.12),
    ("serpent", "bite"): ("head", 0.7, 0.15), ("serpent", "strike"): ("head", 0.7, 0.15),
}
# One strike stands out from the limb's usual speed: 15 times it and more in real clips, 2 to 4 times in a shaking body. Punches and
# kicks come in a row, and their limits lie above what a shake reaches.
STANDS_OUT_MIN, BLOWS_IN_A_ROW = 5.0, ("punch", "kick")
ENDS = {"hand": ("hand_l", "hand_r"), "head": ("head", "jaw")}


def _ends(spec: ArticulationSpec, kind: str) -> list[int]:
    if kind in ENDS:
        return [n for n in (_find(spec, name) for name in ENDS[kind]) if n is not None]
    if kind == "foot":
        index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
        named = [n for n, joint in enumerate(spec.joints) if "foot" in (joint.semantic or "")]
        return named or [index[leg.effector] for leg in legs(spec)]
    return [n for n, joint in enumerate(spec.joints) if kind in (joint.semantic or joint.joint_id).lower()]


def _calm_positions(spec: ArticulationSpec, clip: MotionClip) -> np.ndarray:
    """Joint positions in body heights, each the mean of 5 frames, so that a shake is no movement."""
    p = joint_positions(clip_world(spec, clip)) / body_scale(spec)
    padded = np.pad(p, ((2, 2), (0, 0), (0, 0)), mode="edge")
    total = np.cumsum(np.concatenate([np.zeros((1, *p.shape[1:])), padded]), axis=0)
    return (total[5:] - total[:-5]) / 5.0


def reach_numbers(spec: ArticulationSpec, clip: MotionClip, kind: str) -> dict[str, Any]:
    p, root = _calm_positions(spec, clip), body_root(spec)
    n: dict[str, Any] = {"end_speed_h_s": None, "end_reach_h": None, "stands_out": None, "travel_h": float(np.ptp(p[:, root, :2], axis=0).max())}
    ends, k = _ends(spec, kind), max(1, int(REACH_S * clip.fps))
    if ends and len(p) > k:
        rel = p[:, ends] - p[:, root][:, None]
        speed = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * clip.fps
        fastest = speed[:, int(speed.max(axis=0).argmax())]
        n["end_speed_h_s"] = float(fastest.max())
        n["stands_out"] = float(min(fastest.max() / max(float(np.median(fastest)), 1e-6), 1e6))
        n["end_reach_h"] = float(np.linalg.norm(rel[k:] - rel[:-k], axis=-1).max())
    return n


def reach_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any] | None:
    """The limb of a strike, fast and far enough on a body that stays put. None for other cases."""
    if (family, action) not in REACHES:
        return None
    kind, speed, reach = REACHES[family, action]
    n = reach_numbers(spec, clip, kind)
    ok = (n["end_speed_h_s"] is not None and n["end_speed_h_s"] >= speed and n["end_reach_h"] >= reach
          and n["travel_h"] <= REACH_TRAVEL_MAX_H and (action in BLOWS_IN_A_ROW or n["stands_out"] >= STANDS_OUT_MIN))
    return {"rule": REACH_RULE, "pass": bool(ok), "numbers": _plain(n)}


# A creature that walks or turns uses its legs: a rest pose carried along, or turned on the spot, passed (22 December).
WALK_LIFTS_MIN, IN_PLACE_LIFTS_MIN, TURN_LIFTS_MIN, TURN_BEND_MIN_H, WINGS_TOGETHER_MIN = 4, 8, 2, 0.05, 0.5
WALK_STRIDE_MIN_H = {"arthropod": 0.18}          # else 0.08: eight thin legs shake farther


def _wings_together(spec: ArticulationSpec, positions: np.ndarray) -> float | None:
    """How alike the two wing tips' heights move, from -1 to 1 (None without two wings)."""
    chains = [_wing_chain(spec, side) for side in ("l", "r")]
    if None in chains:
        return None
    root = positions[:, body_root(spec), 2]
    return _correlation(positions[:, chains[0][-1], 2] - root, positions[:, chains[1][-1], 2] - root)


def step_numbers(spec: ArticulationSpec, clip: MotionClip) -> dict[str, Any]:
    """Foot lifts of all legs and of the laziest, the middle leg's stride against the hips, and how much the body bends."""
    p, root = _calm_positions(spec, clip), body_root(spec)
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    feet = [index[leg.effector] for leg in legs(spec)]
    away = np.linalg.norm(p - p[:, root][:, None], axis=-1)
    n: dict[str, Any] = {"lifts": None, "fewest_lifts": None, "stride_h": None, "bend_h": float(np.ptp(away, axis=0).max())}
    if feet:
        up = p[:, feet, 2] - np.percentile(p[:, feet, 2], 5, axis=0)
        lifts = [profile_d21._lift_events(up[:, k]) for k in range(len(feet))]
        rel = p[:, feet, :2] - p[:, root, :2][:, None]
        n.update(lifts=int(sum(lifts)), fewest_lifts=int(min(lifts)), stride_h=float(np.median(np.linalg.norm(np.ptp(rel, axis=0), axis=-1))))
    return n


def humanoid_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any] | None:
    """The reviewer's humanoid rule for ``action`` on ``clip``, or None when this (family, action) has none."""
    if family != "humanoid" or action not in HUMANOID_RULES:
        return None
    n = humanoid_numbers(spec, clip)

    def have(*keys: str) -> bool:
        return all(n.get(key) is not None for key in keys)

    if action == "jump":
        ok = (have("air_s") and n["air_s"] >= JUMP_AIR_S and n["root_rise_h"] >= JUMP_RISE_MIN
              and abs(n["root_drop_h"]) <= JUMP_END_MAX)
    elif action == "fall":
        ok = have("head_end_h") and n["root_drop_h"] >= FALL_DROP_MIN and n["head_end_h"] <= FALL_HEAD_MAX
    elif action == "turn":
        ok = (have("foot_lifts") and n["turn_deg"] >= TURN_MIN_DEG and n["root_range_h"] <= TURN_RANGE_MAX
              and n["foot_lifts"] >= 1)
    else:  # wave
        ok = (have("hand_raised_s") and n["hand_raised_s"] >= WAVE_RAISED_S and n["wave_swings"] >= WAVE_SWINGS_MIN
              and n["root_range_h"] <= WAVE_RANGE_MAX)
    return {"rule": HUMANOID_RULE, "pass": bool(ok), "numbers": _plain(n)}


RULES_VERSION = "2026-12-26"          # saved with every exam: verdicts of two versions are never compared
# A run is told by its speed in body heights, and a person's hips stand at 0.50 to 0.58 of theirs. An orc with a big head on legs of 0.31 was
# refused eight runs of eight that passed on the body they were made on (26 December): shorter legs than a person's count as a person's.
SHORT_LEGS_H = 0.50
# A rule reads the clip smoothed by this many frames, so that a shake shows no action. The strikes take means of 5 frames themselves, so
# they need less, and a flinch is over in a few frames, so it is read as it is (its own rule asks how long the head stays away).
CALM_FRAMES, CALM_STRIKE_FRAMES = 1.5, 1.0


def score(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any]:
    """One verdict: ``rule`` names the rule used (``m1``, ``d2.1`` or None), ``pass`` is its result or None."""
    from .movement import smooth_clip

    hit = hit_rule(spec, family, action, clip)
    if hit is not None:
        return hit
    quick = smooth_clip(clip, CALM_STRIKE_FRAMES)
    for rule in (humanoid_rule, strike_rule, bite_rule, reach_rule):
        verdict = rule(spec, family, action, quick)
        if verdict is not None:
            return verdict
    clip = smooth_clip(clip, CALM_FRAMES)
    if family == "humanoid" and action in M1_ACTIONS:
        from .exam import measure, passes

        m = measure(spec, clip)
        return {"rule": "m1", "pass": bool(passes(action, m)), "numbers": _plain(m)}
    for rule in (creature_rule, turn_rule):
        verdict = rule(spec, family, action, clip)
        if verdict is not None:
            return verdict
    positions = joint_positions(clip_world(spec, clip))
    m = profile_d21.measure(spec, positions, body_scale(spec), clip.fps)
    if family == "humanoid" and action == "run":
        from .manifest import leg_height

        m["speed_h_s"] *= max(1.0, SHORT_LEGS_H / max(leg_height(spec), 0.1))
    ruled = profile_d21.rule_passes(action, m)
    if ruled is not None and action in ("walk_forward", "run"):       # a rest pose carried along walked (22 December)
        steps = step_numbers(spec, clip)
        m.update(steps)
        if steps["lifts"] is not None:                                # on the spot only the steps tell it from sitting down or a roar
            least = IN_PLACE_LIFTS_MIN if m["in_place"] and family != "humanoid" else WALK_LIFTS_MIN
            ruled = bool(ruled and steps["lifts"] >= least and steps["fewest_lifts"] >= 1 and steps["stride_h"] >= WALK_STRIDE_MIN_H.get(family, 0.08))
    if ruled is not None and action == "fly_flap":                    # both wings beat together
        m["wings_together"] = _wings_together(spec, positions)
        ruled = bool(ruled and (m["wings_together"] is None or m["wings_together"] >= WINGS_TOGETHER_MIN))
    if family == "arthropod" and action in ("bite", "claw"):
        ruled = None                                                  # no rule tells it from a shake (see reach-v1)
    if ruled is None:
        from .exam_posture import posture_rule

        posture = posture_rule(spec, family, action, clip)
        if posture is not None:
            return {**posture, "numbers": _plain(posture["numbers"])}
    out: dict[str, Any] = {"rule": "d2.1" if ruled is not None else None, "pass": ruled, "numbers": _plain(m)}
    if ruled is None:
        verdict = judge(spec, clip, action=action, in_place=action in IN_PLACE_ACTIONS)
        out["d6_action_check"] = verdict.checks.get("action")
        out["d6_issues"] = verdict.issues[:3]
    return out


def _plain(m: dict) -> dict:
    return {k: (round(float(v), 4) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
            for k, v in m.items() if not isinstance(v, list)}


def run_exam_set(exam_set: Path, clips: Path, *, out: Path | None = None) -> dict:
    """Score every clip under ``clips/<rig>/<rig>_<action>_<seed>.npz`` (the baseline's layout) for the exam set.

    Rigs whose file does not match its recorded hash are refused, as in ``baseline.load_exam_set``. Counts per rig and
    action are passes / scored for ruled cells; unruled cells list their clips for the owner's look."""
    from .baseline import load_exam_set

    exam, rigs, refused = load_exam_set(Path(exam_set))
    families = {r["id"]: r["family"] for r in exam.get("rigs", [])}
    rows, counts = [], {}
    for rig_id, rig_path in rigs.items():
        spec = ArticulationSpec.model_validate_json(rig_path.read_text(encoding="utf-8"))
        family = families[rig_id]
        for action in sorted(exam.get("prompts", {}).get(family, {})):
            for seed in exam.get("seeds", [1, 2, 3]):
                path = Path(clips) / rig_id / f"{rig_id}_{action}_{seed}.npz"
                if not path.exists():
                    continue
                verdict = score(spec, family, action, MotionClip.load(path))
                rows.append({"rig": rig_id, "family": family, "action": action, "seed": seed,
                             "clip": path.relative_to(clips).as_posix(), **verdict})
                cell = counts.setdefault(rig_id, {}).setdefault(action, {"rule": verdict["rule"], "pass": 0, "scored": 0,
                                                                          "unruled": 0})
                if verdict["pass"] is None:
                    cell["unruled"] += 1
                else:
                    cell["pass"] += int(verdict["pass"])
                    cell["scored"] += 1
    seeds = len(exam.get("seeds", [1, 2, 3]))
    need = math.ceil(2 * seeds / 3)
    gate = {f"{rig}/{action}": cell["pass"] >= need for rig, cells in counts.items() for action, cell in cells.items()
            if cell["rule"] is not None and cell["scored"] == seeds}
    result = {"exam_set": exam.get("version"), "refused_rigs": refused, "seeds": seeds, "gate_needs": f"{need}/{seeds}",
              "counts": counts, "ruled_cells_passing": gate,
              "unruled_actions": sorted({r["action"] for r in rows if r["rule"] is None}), "samples": rows}
    out = Path(out or clips)
    out.mkdir(parents=True, exist_ok=True)
    (out / "exam_rules.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    write_page(out / "exam_rules.html", result)
    return result


def write_page(path: Path, result: dict) -> Path:
    parts = ["<!DOCTYPE html><meta charset='utf-8'><title>Exam by family</title>",
             "<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse}td,th{border:1px solid #ccc;"
             "padding:4px 8px}.ok{background:#dff3df}.no{background:#f6dede}.none{background:#eee}</style>",
             "<h1>Exam by family</h1>",
             f"<p>Ruled cells pass with {html.escape(result['gate_needs'])} seeds. Grey cells have no exam rule yet "
             "(the reviewer decides); the D6 judge's action check is shown there for information only.</p>",
             "<table><tr><th>rig</th><th>action</th><th>rule</th><th>passes</th><th>D6 action check (info)</th></tr>"]
    info: dict[tuple[str, str], list[str]] = {}
    for row in result["samples"]:
        if row["rule"] is None:
            info.setdefault((row["rig"], row["action"]), []).append("yes" if row.get("d6_action_check") else "no")
    for rig, cells in result["counts"].items():
        for action, cell in cells.items():
            if cell["rule"] is None:
                css, passes, d6 = "none", f"{cell['unruled']} clip(s), look", " ".join(info.get((rig, action), []))
            else:
                ok = result["ruled_cells_passing"].get(f"{rig}/{action}")
                css, passes, d6 = ("ok" if ok else "no"), f"{cell['pass']}/{cell['scored']}", ""
            parts.append(f"<tr class='{css}'><td>{html.escape(rig)}</td><td>{html.escape(action)}</td>"
                         f"<td>{html.escape(str(cell['rule']))}</td><td>{passes}</td><td>{html.escape(d6)}</td></tr>")
    parts.append("</table>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def main() -> None:
    from .manifest import data_root

    parser = argparse.ArgumentParser(prog="forge_motion.exam_rules")
    parser.add_argument("--clips", type=Path, required=True, help="folder with <rig>/<rig>_<action>_<seed>.npz clips")
    parser.add_argument("--exam-set", type=Path, default=data_root() / "train" / "exam-set-v1")
    args = parser.parse_args()
    result = run_exam_set(args.exam_set, args.clips)
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=1))


if __name__ == "__main__":
    main()
