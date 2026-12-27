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
* ``twisted``: a bone of a person's back or neck that is turned about its own length by more than ``TWISTED_DEG``. Every joint is in its
  place then, and the skin between two of them is wrung: pictures of a mannequin showed it, and no other measure did (26 December);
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

from .legs import crossing
from .spine import TWISTED_DEG, twists

UNDER_H, UNDER_S = 0.15, 0.1                 # body heights under the ground, and for how long
THROUGH_S = 0.1              # shins that meet for less are a brush, not a leg inside the other
STILL_DEG, STILL_S, MOVED_DEG, REST_MOVES_DEG = 0.02, 0.4, 1.0, 0.2      # a turn a frame that is none; how long; a limb that moves; a body that does
JUMP_DEG, JUMP_TIMES = 60.0, 10.0            # a turn a frame, and how many times its neighbours' it must be
LEAP_H, LEAP_TIMES, LEAP_REST_H = 0.10, 4.0, 0.005   # body heights in one frame against the hips, times the frames beside it, and their floor
OFF_THE_GROUND = {"fly_flap", "glide", "dive", "hover", "take_off", "land", "swim"}      # no foot stands: the ground is not known
# How long nothing of a body may be near the floor, in seconds: longer than any leap in a run; a jump has its own; a climber holds on elsewhere.
AIR_H, AIR_S = 0.10, {None: 0.5, "jump": 1.0, "climb": None, **dict.fromkeys(OFF_THE_GROUND)}
COMES_TO_REST, LAST_S, LAST_H_S = ("die", "fall", "lie", "sit"), 0.25, 0.5       # actions that end lying or sitting; how the hips may still move, body heights a second
KICK_LEGS = 0.8                                                                   # how high the foot of a usual kick goes, in lengths of the leg
CLIMB_LEGS = 0.5                                                                  # how far the hips go up in a climb of a few seconds, in lengths of the leg
DANCE_LEGS = 0.45                                                                 # how far each foot of a dance goes in a second, in lengths of the leg
WAVES = 0.43                                                                      # the share of a usual wave in which one hand is up and away from the other
ONE_KNEE_H = 0.15             # on one knee, the other is this much higher (body heights): the middle of 270 recorded windows is 0.155
AROUND_DEG = 20.0             # who turns around ends up facing back, within so much
STANDS, BENT = 0.95, 0.65                                                         # the hips' height over the feet, in lengths of the leg: standing, and bent as deep as a fall may begin
LIMBS = ("upper_arm", "lower_arm", "hand", "thigh", "calf", "foot", "front_", "back_", "leg_", "wing")


def _turns(clip: MotionClip) -> np.ndarray:
    """(T - 1, J) degrees each joint turns from frame to frame."""
    dot = np.abs((clip.rotations[1:] * clip.rotations[:-1]).sum(axis=-1)).clip(0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def no_body_part(spec: ArticulationSpec) -> set[int]:
    """The parentless bone that only marks where the character stands, and what hangs on it without leading to a body part: the point a
    knee is aimed at, for instance. A kneeling woman was lifted off the floor because that point had touched it (26 December)."""
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    marks = {n for n, joint in enumerate(spec.joints) if joint.parent_id is None and not joint.semantic}
    leads = set()
    for n, joint in enumerate(spec.joints):
        while joint.semantic and n is not None and n not in leads:
            leads.add(n)
            n = index.get(spec.joints[n].parent_id)
    aside = set(marks)
    for n in range(len(spec.joints)):
        way = [n]
        while way[-1] not in marks and way[-1] not in leads and spec.joints[way[-1]].parent_id is not None:
            way.append(index[spec.joints[way[-1]].parent_id])
        if way[-1] in marks:
            aside.update(way)
    return aside


def in_the_air(spec: ArticulationSpec, heights: np.ndarray) -> np.ndarray:
    """(T,) how far the lowest joint is above the floor of the rest pose, in body heights, from (T, J) world heights."""
    aside = no_body_part(spec)
    body = [n for n in range(len(spec.joints)) if n not in aside]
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
        under[:, sorted(no_body_part(spec))] = -np.inf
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
    if spec.family == "humanoid":
        for name, turn in twists(spec, clip).items():
            wrung = next((run for run in _runs(turn > TWISTED_DEG) if (run[1] - run[0]) / fps >= UNDER_S), None)
            if wrung:
                faults.append({"fault": "twisted", "joint": name, "from_s": round(wrung[0] / fps, 2), "to_s": round(wrung[1] / fps, 2),
                               "how_much": f"{turn[wrung[0]:wrung[1]].max():.0f} degrees about its own length"})
                break
        for start, end in _runs(crossing(spec, clip)):
            if (end - start) / fps >= THROUGH_S:
                faults.append({"fault": "legs through each other", "joint": None, "from_s": round(start / fps, 2), "to_s": round(end / fps, 2),
                               "how_much": "the shins of a standing person meet"})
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

    Read for a person's kick, climb, dance, fall, wave, turn and for a kneel on one knee. The rule passes a kick that is fast, so the first of eight tries was handed over
    with the foot 0.42 to 0.66 of a leg up while others of the eight reached 1.0 to 1.4. Half of 665 recorded kicks reach 0.8. A kick
    that is asked to be low, or at a ball, is left alone. No rule reads a climb: three of eight tries go down, as half of the recordings
    do, and one of those was handed over for "climbs a ladder". No rule reads a dance either, and the first try was the stillest of the
    eight; three quarters of 400 recorded dances move each foot 0.45 of a leg a second. A fall began with bent knees, and recorded ones
    begin standing. The wave handed over folded both hands at the chest for 1.3 of its 4 seconds, while another of the eight waved
    for 2.4; half of 998 recorded waves hold one hand up and away from the other for 1.7. A knight asked to kneel on one knee went down on both, though
    others of its eight tries did as asked, and "turns around" stopped at 141 degrees (all 26 December)."""
    at = {joint.semantic: n for n, joint in enumerate(spec.joints)}
    if (spec.family != "humanoid" or action not in ("kick", "climb", "dance", "fall", "die", "wave", "crouch", "turn")
            or not {"pelvis", "thigh_l", "thigh_r", "foot_l", "foot_r"} <= set(at)):
        return 0.0
    words, places = prompt.lower(), joint_positions(clip_world(spec, clip))
    up = places[..., 2]
    leg = float(np.linalg.norm([spec.joints[at[part]].translation for part in ("calf_l", "foot_l") if part in at], axis=1).sum()) or 1.0
    if action == "wave":
        if not {"hand_l", "hand_r", "upper_arm_l", "upper_arm_r"} <= set(at):
            return 0.0
        raised = up[:, [at["hand_l"], at["hand_r"]]].max(axis=1) > up[:, [at["upper_arm_l"], at["upper_arm_r"]]].mean(axis=1)
        apart = np.linalg.norm(places[:, at["hand_l"]] - places[:, at["hand_r"]], axis=1) > leg / 3
        return 0.9 * max(0.0, 1.0 - float((raised & apart).mean()) / WAVES)
    if action == "turn":
        if not re.search(r"\baround\b|\bback\b", words) or len(places) < 2:
            return 0.0
        across = places[:, at["thigh_l"], :2] - places[:, at["thigh_r"], :2]
        way = np.degrees(np.unwrap(np.arctan2(across[:, 1], across[:, 0])))
        off = abs(abs(float(way[-1] - way[0])) - 180.0) - AROUND_DEG             # too little or too much
        return 0.9 * min(1.0, max(0.0, off / (180.0 - AROUND_DEG)))
    if action == "crouch":
        if not re.search(r"\bone knee\b|\ba knee\b", words) or not {"calf_l", "calf_r"} <= set(at):
            return 0.0
        knees = np.sort(up[:, [at["calf_l"], at["calf_r"]]], axis=1) / (standing_height(spec) or 1.0)
        end = knees[-max(len(knees) // 3, 1):]                              # where it has come to: the last third
        return 0.9 * min(1.0, max(0.0, 1.0 - float(np.median(end[:, 1] - end[:, 0])) / ONE_KNEE_H))
    if action == "climb":
        way = -1 if re.search(r"\b(down|descend\w*)\b", words) and not re.search(r"\bup\b", words) else 1
        tenth = max(len(up) // 10, 1)
        risen = way * float(up[-tenth:, at["pelvis"]].mean() - up[:tenth, at["pelvis"]].mean()) / leg
        return 0.9 * min(1.0, max(0.0, 1.0 - risen / CLIMB_LEGS))
    if action == "dance":
        if re.search(r"\b(slow\w*|sways?|swaying|gentl[ey]|spot|place|still)\b", words) or len(places) < 2:
            return 0.0
        gone = np.linalg.norm(np.diff(places[:, [at["foot_l"], at["foot_r"]], :2], axis=0), axis=-1).sum() / 2 / leg
        return 0.9 * max(0.0, 1.0 - float(gone) / (DANCE_LEGS * len(places) / clip.fps))
    if action in ("fall", "die"):
        if re.search(r"\b(kneel\w*|knees|sit\w*|seated|chair|crouch\w*|lying|bed|crawl\w*)\b", words):
            return 0.0
        high = float(up[0, [at["thigh_l"], at["thigh_r"]]].mean() - up[0, [at["foot_l"], at["foot_r"]]].min()) / leg
        return 0.9 * min(1.0, max(0.0, (STANDS - high) / (STANDS - BENT)))
    if re.search(r"\b(low|ball|legs|shins?|knees?|ankles?)\b", words):
        return 0.0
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
