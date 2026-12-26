"""What is wrong with a motion, measured (23 December): no model, a second a clip on a processor.

T3, a trained critic, was to answer this. On faults nobody had made for its training it found a quarter at best while calling one
clean clip in twenty bad. These measures are plain and name the joint and the moment. On 348 real clips of held-back performances they
flag 12% of people's (some of those are faults of the capture) and more of creatures' (18% in all); of 245 clips with a limb that stops
they find 90%, of 200 shaking ones 58%, and a pose carried to a skeleton it does not fit they do not see (12%). Each is held against
what real clips do:

* ``shakes`` and ``feet slide``: the movement band (``movement.py``), 1.5 times the limit real clips of that kind of body keep;
* ``through the floor``: a joint well under the ground the feet stand on, for a tenth of a second or longer. Not asked of an
  action in the air or the water when it is named: a flying bird's feet are tucked up, and its wing tips and its beak in a dive
  were read as under their ground in 17 of 18 clips (23 December). Without the action's name a flying body can still be flagged.
  The ground is never lower than the floor of the rest pose: of 109 people's clips whose body sank 0.15 heights and more, 54 took their
  feet along and passed (24 December), while no real clip goes 0.05 under that floor (900 of people, 390 of creatures that do not land);
* ``hangs in the air``: no joint within ``AIR_H`` of the floor for longer than a jump lasts. Nothing asked for this until
  24 December, when pictures showed recordings played half a body height up with every number in order;
* ``stops dead``: an arm or a leg that does not move at all while it moved before or after and the rest goes on;
* ``jumps``: a joint thrown out of its path for a frame or two, or a cut in the motion;
* ``leaps``: a hand, a foot or a knee that is somewhere else in the next frame and goes on from there. Of real windows 11 in 3,000
  have one; of T2's delivered exam clips 105 in 1,320 had one until 23 December, most of them made by the foot planting, and no
  rule saw it because the turn of each joint stayed under ``jumps``' 60 degrees;
* ``ends in the middle``: a person who dies, falls, lies down or sits down, and whose hips still move in the last quarter second of the
  clip. Of real recordings of the four, 1 to 4 in 100 do; of eight falls of T2, five did, and one was handed over with its body still in
  the air (26 December). Asked when the action is named;
* the action's own rule (``exam_rules``), when the action is named."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, rest_world, standing_height
from text2model_forge.learn.synth.rigs import legs

UNDER_H, UNDER_S = 0.15, 0.1                 # body heights under the ground, and for how long
STILL_DEG, STILL_S, MOVED_DEG, REST_MOVES_DEG = 0.02, 0.4, 1.0, 0.2      # a turn a frame that is none; how long; a limb that moves; a body that does
JUMP_DEG, JUMP_TIMES = 60.0, 10.0            # a turn a frame, and how many times its neighbours' it must be
LEAP_H, LEAP_TIMES, LEAP_REST_H = 0.10, 4.0, 0.005   # body heights in one frame against the hips, times the frames beside it, and their floor
OFF_THE_GROUND = {"fly_flap", "glide", "dive", "hover", "take_off", "land", "swim"}      # no foot stands: the ground is not known
# How long nothing of a body may be near the floor, in seconds: longer than any leap in a run; a jump has its own; a climber holds on elsewhere.
AIR_H, AIR_S = 0.10, {None: 0.5, "jump": 1.0, "climb": None, **dict.fromkeys(OFF_THE_GROUND)}
COMES_TO_REST, LAST_S, LAST_H_S = ("die", "fall", "lie", "sit"), 0.25, 0.5       # actions that end lying or sitting; how the hips may still move, body heights a second
KICK_LEGS = 0.8                                                                   # how high the foot of a usual kick goes, in lengths of the leg
LIMBS = ("upper_arm", "lower_arm", "hand", "thigh", "calf", "foot", "front_", "back_", "leg_", "wing")


def _turns(clip: MotionClip) -> np.ndarray:
    """(T - 1, J) degrees each joint turns from frame to frame."""
    dot = np.abs((clip.rotations[1:] * clip.rotations[:-1]).sum(axis=-1)).clip(0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def in_the_air(spec: ArticulationSpec, heights: np.ndarray) -> np.ndarray:
    """(T,) how far the lowest joint is above the floor of the rest pose, in body heights, from (T, J) world heights. A parentless bone
    with no body part only marks where the character stands."""
    body = [n for n, joint in enumerate(spec.joints) if joint.parent_id is not None or joint.semantic]
    return (heights[:, body].min(axis=1) - float(rest_world(spec)[:, 2, 3].min())) / (standing_height(spec) or 1.0)


def leaps(spec: ArticulationSpec, clip: MotionClip, places: np.ndarray | None = None) -> list[tuple[str, int, float]]:
    """(joint, frame, body heights) for each joint that is somewhere else in the next frame: it moves ``LEAP_H`` against the hips
    in one frame and ``LEAP_TIMES`` more than in the frame before and the frame after. A fast limb takes several frames."""
    places = joint_positions(clip_world(spec, clip)) if places is None else places
    if len(places) < 3:
        return []
    root = next((n for n, joint in enumerate(spec.joints) if joint.parent_id is None), 0)
    moved = np.linalg.norm(np.diff(places - places[:, root:root + 1], axis=0), axis=-1) / (standing_height(spec) or 1.0)
    found = []
    for n in np.flatnonzero(moved[1:-1].max(axis=0, initial=0.0) > LEAP_H):
        frame = 1 + int(moved[1:-1, n].argmax())
        if moved[frame, n] > LEAP_TIMES * max(float(moved[frame - 1, n]), float(moved[frame + 1, n]), LEAP_REST_H):
            found.append((spec.joints[n].joint_id, frame, float(moved[frame, n])))
    return found


def check(spec: ArticulationSpec, clip: MotionClip, action: str | None = None) -> dict[str, Any]:
    """``{"sound": bool, "faults": [{"fault", "joint", "from_s", "to_s", "how_much"}], "numbers", "action"}``."""
    from .movement import MARGIN, limits_for, load_band, movement_numbers, size_of

    fps, height, faults = clip.fps, standing_height(spec) or 1.0, []
    names = [joint.joint_id for joint in spec.joints]
    order = [clip.joint_ids.index(name) for name in names]
    places = joint_positions(clip_world(spec, clip))
    numbers, limits = movement_numbers(spec, clip), limits_for(load_band() or {}, spec.family, action, size_of(spec))
    if limits is not None:
        for metric, name in (("jerk", "shakes"), ("jitter", "shakes"), ("foot_slide", "feet slide")):
            if numbers.get(metric) is not None and limits.get(metric) is not None and numbers[metric] > MARGIN * limits[metric]:
                if not any(fault["fault"] == name for fault in faults):
                    faults.append({"fault": name, "joint": None, "from_s": 0.0, "to_s": round(clip.frames / fps, 2),
                                   "how_much": f"{numbers[metric] / limits[metric]:.1f} times what real clips do"})
    index = {name: n for n, name in enumerate(names)}
    feet = [index[leg.effector] for leg in legs(spec)]
    if feet and action not in OFF_THE_GROUND:
        ground = float(np.percentile(places[:, feet, 2].min(axis=1), 5))
        ground = max(ground, float(rest_world(spec)[:, 2, 3].min()))
        under = (ground - places[..., 2]) / height
        # A parentless bone with no body part only marks where the character stands (as in ``learn.synth.judge``): inside a clip it goes
        # down with the hips, and every crouch on such a skeleton was "through the floor, root" (24 December).
        under[:, [n for n, joint in enumerate(spec.joints) if joint.parent_id is None and not joint.semantic]] = -np.inf
        worst = int(under.max(axis=0).argmax())
        for start, end in _runs(under.max(axis=1) > UNDER_H):
            if (end - start) / fps >= UNDER_S:
                worst = int(under[start:end].max(axis=0).argmax())
                faults.append({"fault": "through the floor", "joint": names[worst], "from_s": round(start / fps, 2), "to_s": round(end / fps, 2),
                               "how_much": f"{under[start:end, worst].max():.2f} body heights under"})
    longest = AIR_S.get(action, AIR_S[None])
    if feet and longest is not None:
        air = in_the_air(spec, places[..., 2])
        for start, end in _runs(air > AIR_H):
            if (end - start) / fps > longest:
                faults.append({"fault": "hangs in the air", "joint": None, "from_s": round(start / fps, 2), "to_s": round(end / fps, 2),
                               "how_much": f"{air[start:end].max():.2f} body heights over the floor"})
                break
    turned = _turns(clip)[:, order]
    limb = [n for n, joint in enumerate(spec.joints) if (joint.semantic or "").startswith(LIMBS) and turned[:, n].max(initial=0.0) > MOVED_DEG]
    body = np.median(turned[:, limb], axis=1) if limb else np.zeros(len(turned))
    for n in limb:
        for start, end in _runs(turned[:, n] < STILL_DEG):
            # A limb that comes to rest slows down first; one that drops out stops within a frame and starts again as suddenly.
            near = np.concatenate([turned[max(0, start - 6):start, n], turned[end:end + 6, n]])
            sudden = start > 0 and end < len(turned) and min(turned[start - 1, n], turned[end, n]) > MOVED_DEG
            if sudden and (end - start) / fps >= STILL_S and body[start:end].mean() > REST_MOVES_DEG:
                faults.append({"fault": "stops dead", "joint": names[n], "from_s": round(start / fps, 2), "to_s": round(end / fps, 2),
                               "how_much": f"{np.median(near):.1f} degrees a frame before and after"})
    for n in range(len(names)):
        for frame in np.flatnonzero(turned[:, n] > JUMP_DEG):
            near = np.concatenate([turned[max(0, frame - 4):max(0, frame - 1), n], turned[frame + 2:frame + 5, n]])
            if len(near) and turned[frame, n] > JUMP_TIMES * max(float(np.median(near)), 1.0):
                faults.append({"fault": "jumps", "joint": names[n], "from_s": round(frame / fps, 2), "to_s": round((frame + 1) / fps, 2),
                               "how_much": f"{turned[frame, n]:.0f} degrees in a frame"})
                break
    for name, frame, size in leaps(spec, clip, places)[:1]:
        faults.append({"fault": "leaps", "joint": name, "from_s": round(frame / fps, 2), "to_s": round((frame + 1) / fps, 2),
                       "how_much": f"{size:.2f} body heights in a frame"})
    if spec.family == "humanoid" and action in COMES_TO_REST and clip.frames > LAST_S * fps + 1:
        from .exam_rules import body_root

        last = places[-round(LAST_S * fps) - 1:, body_root(spec)]
        speed = float(np.linalg.norm(np.diff(last, axis=0), axis=1).mean()) * fps / height
        if speed > LAST_H_S:
            faults.append({"fault": "ends in the middle", "joint": None, "from_s": round((clip.frames - len(last)) / fps, 2), "to_s": round(clip.frames / fps, 2),
                           "how_much": f"the hips still move {speed:.1f} body heights a second"})
    out: dict[str, Any] = {"sound": not faults, "faults": faults,
                           "numbers": {k: None if v is None else round(float(v), 4) for k, v in numbers.items()}}
    if action:
        from .exam_rules import score

        verdict = score(spec, spec.family, action, clip)
        out["action"] = {"asked": action, "shown": verdict["pass"], "rule": verdict.get("rule")}
    return out


def unclear(spec: ArticulationSpec, action: str, prompt: str, clip: MotionClip) -> float:
    """0 for a clip that shows its action as clearly as the usual recording of it, up to 0.9 for one that hardly does.

    Read for a person's kick only. The rule passes a kick that is fast, so the first of eight tries was handed over with the foot
    0.42 to 0.66 of a leg up while others of the eight reached 1.0 to 1.4 (26 December). Half of 665 recorded kicks reach 0.8.
    A kick that is asked to be low, or at a ball, is left alone."""
    if spec.family != "humanoid" or action != "kick" or re.search(r"\b(low|ball|legs|shins?|knees?|ankles?)\b", prompt.lower()):
        return 0.0
    at = {joint.semantic: n for n, joint in enumerate(spec.joints)}
    if not {"thigh_l", "thigh_r", "foot_l", "foot_r"} <= set(at):
        return 0.0
    up = joint_positions(clip_world(spec, clip))[..., 2]
    risen = max(float(np.ptp(up[:, at[f"foot_{side}"]]) / max(up[0, at[f"thigh_{side}"]] - up[:, at[f"foot_{side}"]].min(), 1e-6)) for side in "lr")
    return 0.9 * max(0.0, 1.0 - risen / KICK_LEGS)


def soundest(spec: ArticulationSpec, action: str, prompt: str, clips: list[MotionClip]) -> list[float]:
    """For ``animate``'s pick among the tries that pass the action's rule (or that no rule reads): how many faults each has, so
    the first try without one is handed over. Of T2's 280 ruled requests for people 253 had a passing try and 232 a passing
    try without a fault; the first passing try had a fault in about one request in eight (23 December). This is the job the
    trained critic was meant to do. Of tries with as many faults the clearer one goes first (``unclear``)."""
    return [len(check(spec, clip, action)["faults"]) + unclear(spec, action, prompt, clip) for clip in clips]


soundest.name = "check"
soundest.perfect = 0.0          # no fault, and clear: no later try can be better
