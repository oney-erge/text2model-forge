"""Training windows from animated creature files (plan step P2c).

``creature_packs`` reads a file into a reference rig. This module turns its clips into 4 s windows with the generator's
own machinery (``v3``): short cycles are tiled, in-place gaits get the travel their feet imply, one-shot actions get an
idle before and after, and every window passes the same measured checks as the Mesh2Motion sets. Each source clip is
used two ways:

- on the creature's own skeleton, with its name in the captions ("A wolf gallops forward.");
- on several of Forge's generated skeletons of the same family, so one animation teaches many bodies.

Each row names its source clip, which is its performance: the release keeps a performance in one split.
"""
from __future__ import annotations

import dataclasses
import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...articulation.ik import detect_contacts, plant_contacts, two_bone_ik
from ...articulation.motion import MotionClip, clip_world, matrix_to_quat, quat_multiply, rest_world
from ...articulation.retarget import retarget
from ..curation import taxonomy as T
from ..curation.wording import wordings
from . import reference as R
from . import v3
from .rigs import body_scale, make_rig
from .rigs import legs as find_legs

Recipe = v3.Recipe
LOOPS = {"idle", "walk_forward", "trot", "gallop", "run", "fly_flap", "glide", "swim", "slither", "eat", "sleep", "dance"}

# A clip's name -> the action it shows, first match wins. None: known and not used.
NAMES: dict[str, list[tuple[str, str | None]]] = {
    "quadruped": [(r"hit|react|hurt|damage", "hit_react"), (r"death|die|dead", "die"), (r"headbut|kick", None), (r"gallop_?jump|run_?jump", None),
                  (r"jump_?(to_?idle|start|loop)", None), (r"jump|leap", "jump"), (r"eat|graz|digging", "eat"), (r"walk", "walk_forward"),
                  (r"trot", "trot"), (r"gallop|run|sprint", "gallop"), (r"bite|attack", "bite"), (r"sleep", "sleep"), (r"sit", "sit"),
                  (r"headlow|head_low", None), (r"idle|breath|stand", "idle"), (r"howl|roar|bark", "roar")],
    "kaiju": [(r"hit|react|hurt", "hit_react"), (r"death|die", "die"), (r"jump", None), (r"walk", "walk_forward"), (r"run", "run"),
              (r"bite|attack", "bite"), (r"idle", "idle"), (r"roar", "roar")],
    "arthropod": [(r"hit|react", "hit_react"), (r"death|die", "die"), (r"jump", None), (r"walk|crawl|scuttl", "walk_forward"), (r"run", "walk_forward"),
                  (r"bite|attack|sting", "bite"), (r"idle", "idle"), (r"eat", "eat")],
    "serpent": [(r"hit", "hit_react"), (r"death|die", "die"), (r"jump", None), (r"walk|slither|crawl|move", "slither"), (r"attack|bite|strike", "strike"),
                (r"idle", "idle")],
    "marine": [(r"out_?of", None), (r"death|die", None), (r"attack|bite", None), (r"impul", None), (r"swim|fast|normal", "swim"), (r"idle", "idle")],
    "bird": [(r"hit", "hit_react"), (r"death|die", "die"), (r"attack", None), (r"walk", "walk_forward"), (r"run", "run"), (r"glid|soar", "glide"),
             (r"take_?off", "take_off"), (r"land", "land"), (r"fly|flap|hover", "fly_flap"), (r"peck|eat", "eat"), (r"idle", "idle")],
    "dragon": [(r"hit", None), (r"death|die", None), (r"attack", None), (r"glid", "glide"), (r"fly|flap", "fly_flap")],
}

# People: a clip's name -> (action, what else the recipe says). First match wins; None: known and not used. Weapon swings, blocks
# and spells say the weapon only where the name does. "Duck" is the verb. Sitting on chairs, tools and reloads have no action, and
# KayKit's "Crouching" is a crouched walk; its two slams hang in the air on our bodies.
_NO = None
PEOPLE: list[tuple[str, tuple[str, dict] | None]] = [
    (r"(melee|bow|fishing|skeletons|inactive)\w*idle|crouching|smash|slam|pose$|chair|reload|aiming|holding|_gun|shoot_|idle_(attack|weapon|sword|neutral)|run_(attack|shoot|back|weapon)|jump_(idle|land|start|end|loop)", _NO),
    (r"crawl", ("crawl", dict(loop=True, walk=True, lead="none", checks=("no_glitch", "smooth"), envelope=False))),
    (r"sneaking", ("walk_forward", dict(loop=True, walk=True, lead="none", checks=v3.GROUND, style="sneaky"))),
    (r"walking_back", ("walk_backward", dict(loop=True, walk=True, lead="none", checks=v3.GROUND))),
    (r"strafe_left|run_left", ("strafe", dict(loop=True, lead="none", checks=v3.FALLING, verb="runs sideways to the left"))),
    (r"strafe_right|run_right", ("strafe", dict(loop=True, lead="none", checks=v3.FALLING, verb="runs sideways to the right"))),
    (r"walk", ("walk_forward", dict(loop=True, walk=True, lead="none", checks=v3.STANDING))),
    (r"run", ("run", dict(loop=True, walk=True, lead="none", checks=v3.FALLING))),
    (r"dodge_(back|left|right)", ("dodge", dict(checks=v3.FALLING, envelope=False))),
    (r"dodge_forward", ("dodge", dict(checks=v3.FALLING, envelope=False, verb="lunges forward out of the way"))),
    (r"roll", ("dodge", dict(checks=v3.FALLING, verb="rolls forward out of the way"))),
    (r"resurrect|awaken_floor|lie_standup", ("get_up", dict(lead="out", anchor="end", checks=v3.FALLING))),
    (r"death|^dea$", ("die", dict(lead="in", retime=(0.9, 1.15), checks=v3.FALLING))),
    (r"block_hit", ("block", dict(checks=v3.GROUND, verb="takes a blow on the shield", props=(v3.SWORD, v3.SHIELD)))),
    (r"block", ("block", dict(checks=v3.GROUND))), (r"hit|react", ("hit_react", dict(checks=v3.GROUND, envelope=False))),
    (r"kick", ("kick", dict(checks=v3.FALLING))), (r"punch|^pun$", ("punch", dict(checks=v3.GROUND))),
    (r"staff_attack", ("attack_strike", dict(checks=v3.GROUND, props=(v3.STAFF,), verb="strikes with a staff"))),
    (r"jump_chop", ("attack_strike", dict(checks=v3.FALLING, verb="leaps and chops down with a weapon"))),
    (r"attack_spin", ("attack_strike", dict(checks=v3.FALLING, verb="spins around, swinging a weapon"))),
    (r"stab", ("attack_thrust", dict(checks=v3.GROUND))), (r"slash|slice|chop$|^swo$|2h_attack", ("attack_strike", dict(checks=v3.GROUND))),
    (r"summon", ("cast", dict(checks=v3.GROUND, verb="casts a long summoning spell"))), (r"spell|magic", ("cast", dict(checks=v3.GROUND))),
    (r"bow_(draw|release)", ("shoot_bow", dict(checks=v3.GROUND, props=(v3.BOW,)))),
    (r"1h_shoot$", ("shoot", dict(checks=v3.GROUND, props=(v3.PISTOL,), verb="aims and fires a pistol"))),
    (r"2h_shoot$", ("shoot", dict(checks=v3.GROUND, props=(v3.RIFLE,), verb="aims and fires a rifle"))),
    (r"lie_down", ("lie", dict(lead="in", anchor="end", checks=v3.FALLING))),
    (r"sit_floor_down", ("sit", dict(lead="in", checks=v3.FALLING, verb="sits down on the ground"))),
    (r"sit_floor_standup", ("stand_up", dict(lead="out", anchor="end", checks=v3.FALLING, verb="stands up from the ground"))),
    (r"sit_floor_idle", ("sit", dict(loop=True, lead="none", checks=v3.FALLING, verb="sits on the ground"))),
    (r"crouch|^duck$", ("crouch", dict(loop=True, lead="none", checks=v3.GROUND))),
    (r"^jump(_full\w*)?$|robot_jump", ("jump", dict(checks=v3.FALLING))), (r"pick_?up", ("pick_up", dict(checks=v3.GROUND))),
    (r"^throw", ("throw", dict(checks=v3.GROUND))), (r"wav", ("wave", dict())), (r"cheer", ("gesture", dict(verb="cheers"))),
    (r"taunt|flexing", ("gesture", dict(verb="taunts"))), (r"thumbsup", ("gesture", dict(verb="gives a thumbs up"))),
    (r"(^|_)yes$", ("gesture", dict(verb="nods"))), (r"(^|_)no$", ("gesture", dict(verb="shakes the head"))),
    (r"dance", ("dance", dict(loop=True, lead="none", checks=v3.GROUND))), (r"idle", ("idle", dict(loop=True, lead="none", checks=v3.GROUND))),
]


def person_clip(name: str) -> tuple[str, dict] | None:
    bare = re.sub(r"^.*\|", "", name)
    return next((found for pattern, found in PEOPLE if re.search(pattern, bare, re.I)), None)


@dataclass
class Source:
    """One creature: its reference, what to call it, its rights and which of its clips show which action."""
    key: str
    reference: dict
    subject: str                                              # "A wolf"
    rights: dict
    actions: dict[str, str] = field(default_factory=dict)      # clip name -> action
    travels: bool = False                                     # real capture: its root path is its own
    same_as: dict[str, str] = field(default_factory=dict)      # clip name -> the reference it repeats ("quaternius/cow:Walk")
    idle: str = ""                                            # the clip a one-shot starts from and returns to; "" finds it


CYCLES = {"walk_forward", "trot", "gallop", "run", "fly_flap", "swim", "slither"}


def one_cycle(clip: MotionClip, *, close: float = 0.06, moved: float = 0.2, shortest: int = 8) -> MotionClip:
    """The clip up to its first return to its opening pose, so repeating it keeps the beat. Some packs hold the last pose for
    another second, or store two cycles; a clip that never returns is kept whole."""
    turn = 2 * np.arccos(np.clip(np.abs((clip.rotations * clip.rotations[:1]).sum(-1)), 0, 1)).max(axis=1)
    away = np.flatnonzero(turn > moved)
    if not len(away):
        return clip
    back = [t for t in range(max(shortest, int(away[0]) + 1), clip.frames) if turn[t] < close]
    if not back or back[0] >= clip.frames - 2:
        return clip
    end = back[0]
    while end + 1 < clip.frames and turn[end + 1] < turn[end]:                        # the closest frame of that return
        end += 1
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[:end + 1], root_translation=clip.root_translation[:end + 1],
                      name=clip.name, source=clip.source, licence=clip.licence)


def trot_from_walk(reference: dict, walk: MotionClip) -> MotionClip | None:
    """An in-place trot made from an animal's own walk cycle: the front legs are shifted in time until each swings with the
    opposite hind leg, the cycle runs faster (``recipe_for``) and the body rises twice a cycle. None where no shift gets the
    diagonal pairs together (the exam's trot rule judges every result again)."""
    import sys

    training = R.REPO / "resources" / "training"
    if str(training) not in sys.path:
        sys.path.insert(0, str(training))
    from forge_motion.exam_rules import _gait_rhythm

    spec, roles = reference["spec"], reference["roles"]
    cycle = walk.frames - 1 if v3._is_loop(walk) else walk.frames
    if cycle < 12:
        return None
    children = spec.children()
    front: set[str] = set()
    stack = [roles[f"{top}_{side}"] for side in "lr" for top in ("front_shoulder", "front_upper_leg") if f"{top}_{side}" in roles]
    while stack:
        joint = stack.pop()
        if joint not in front:
            front.add(joint)
            stack += children.get(joint, [])
    columns = [i for i, j in enumerate(walk.joint_ids) if j in front]
    best = None
    h = body_scale(spec)
    for shift in range(cycle):
        rotations = walk.rotations[:cycle].copy()
        rotations[:, columns] = np.roll(rotations[:, columns], shift, axis=0)
        clip = MotionClip(fps=walk.fps, joint_ids=list(walk.joint_ids), rotations=rotations, root_translation=walk.root_translation[:cycle].copy(), name="", source="", licence=walk.licence)
        rhythm = _gait_rhythm(spec, clip_world(spec, clip)[..., :3, 3] / h)
        if rhythm is None:
            return None
        value = rhythm["diagonal_corr"] - rhythm["same_side_corr"]
        if best is None or value > best[0]:
            best = (value, clip, rhythm)
    if best[2]["diagonal_corr"] < 0.55:
        return None
    clip = best[1]
    clip.root_translation[:, 2] += 0.012 * h * np.cos(4 * np.pi * np.arange(cycle) / cycle)
    clip = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=np.concatenate([clip.rotations, clip.rotations[:1]]),
                      root_translation=np.concatenate([clip.root_translation, clip.root_translation[:1]]), name="", source="", licence=walk.licence)
    return clip


def add_trots(source: Source) -> int:
    """A trot for each of the creature's own walks (``trot_from_walk``), as clips named ``<walk>~trot``."""
    added = 0
    for name in [n for n, action in source.actions.items() if action == "walk_forward" and n not in source.same_as]:
        clip = trot_from_walk(source.reference, source.reference["clips"][name])
        if clip is not None:
            source.reference["clips"][f"{name}~trot"] = clip
            source.actions[f"{name}~trot"] = "trot"
            added += 1
    return added


def clip_actions(clips: dict, family: str, overrides: dict[str, str | None] | None = None) -> dict[str, str]:
    """Clip name -> action, by name. A file that holds every action twice (a root-motion copy) gives it once."""
    out, seen = {}, {}
    for name, clip in clips.items():
        if clip.frames < 6:
            continue
        bare = re.sub(r"^.*\|", "", name)
        if family == "humanoid":
            action = (person_clip(name) or (None,))[0]
        else:
            action = next((a for pattern, a in NAMES[family] if re.search(pattern, bare, re.I)), None)
        if overrides and name in overrides:
            action = overrides[name]
        if action is None:
            continue
        if action in CYCLES:
            clips[name] = clip = one_cycle(clip)
        mark = (re.sub(r"[._]?\d+$", "", bare.lower()), clip.frames)
        if mark in seen:
            continue
        seen[mark] = name
        out[name] = action
    return out


def register(source: Source) -> None:
    R.ROLE_MAPS[source.reference["rig"]] = dict(source.reference["roles"])
    if source.reference.get("family") != "humanoid":         # people go the way Mesh2Motion's do: ``reference.to_rig``
        source.reference["move"] = move


FOOT_MATCHED = ("quadruped", "dragon", "bird")                # legs of two bones above the foot; a kaiju's has three


def move(reference: dict, clip: MotionClip, target, family: str, airborne: bool, plant: bool) -> MotionClip:
    """``clip`` on another body: bone directions from the source, and every foot where the source's foot goes.

    Directions alone are not enough between animals: a wolf's shin is twice its thigh and our template's bones are about
    equal, so the copied leg ended above the floor. Each foot's path, measured from its hip and scaled by the two legs'
    heights, is the target, and two-bone IK bends the leg to it. The body's own path comes from the source's hips, not
    from its root, which in a game rig can be a control bone above the back."""
    roles, source = reference["roles"], reference["spec"]
    mapping = {j.joint_id: roles[j.semantic] for j in target.joints if j.semantic in roles}
    length_scaled = family in R.LENGTH_FAMILIES
    moved, _ = retarget(clip, source, target, mapping=mapping, scale_root=not length_scaled, reversed_chains=True)
    s_index = {j.joint_id: i for i, j in enumerate(source.joints)}
    t_index = {j.joint_id: i for i, j in enumerate(target.joints)}
    s_rest, t_rest = rest_world(source)[:, :3, 3], rest_world(target)[:, :3, 3]
    s_path = clip_world(source, clip)[..., :3, 3]
    t_root = next(i for i, j in enumerate(target.joints) if j.parent_id is None)
    hips = s_index[roles["pelvis"]]
    if length_scaled:
        ratio = body_scale(target) / max(float(np.ptp(s_rest[:, 1])), 1e-9)
    else:
        ratio = float((t_rest[t_root, 2] - t_rest[:, 2].min()) / max(s_rest[hips, 2] - s_rest[:, 2].min(), 1e-9))
    moved = MotionClip(fps=moved.fps, joint_ids=list(moved.joint_ids), rotations=moved.rotations,
                       root_translation=(s_path[:, hips] - s_rest[hips]) * ratio, name=clip.name, source=clip.source, licence=clip.licence)
    legs = find_legs(target)
    if legs and not airborne and family in FOOT_MATCHED:
        children = target.children()
        for leg in legs:
            effector, top = t_index[leg.effector], t_index[leg.upper]
            if leg.effector not in mapping or leg.upper not in mapping:
                continue
            # The sole is the joint below the effector where both bodies have one (the paw below the hock).
            toe = next((c for c in children.get(leg.effector, []) if c in mapping and mapping[c] != mapping[leg.effector]), leg.effector)
            hip_s, foot_s = s_index[mapping[leg.upper]], s_index[mapping[toe]]
            scale = float((t_rest[top, 2] - t_rest[t_index[toe], 2]) / max(s_rest[hip_s, 2] - s_rest[foot_s, 2], 1e-9))
            world = clip_world(target, moved)[..., :3, 3]
            wanted = np.empty((moved.frames, 3))
            wanted[:, :2] = world[:, top, :2] + (s_path[:, foot_s, :2] - s_path[:, hip_s, :2]) * scale
            wanted[:, 2] = t_rest[t_index[toe], 2] + (s_path[:, foot_s, 2] - s_rest[foot_s, 2]) * scale
            targets = world[:, effector] + (wanted - world[:, t_index[toe]])
            moved = two_bone_ik(moved, target, leg.effector, targets, np.ones(moved.frames))
    moved = R.ground(target, moved, family, airborne=airborne)
    if not airborne:
        moved = R.lift_tail(target, moved)
    if plant and not airborne and legs:
        feet = [leg.effector for leg in legs]
        moved = plant_contacts(moved, target, feet, detect_contacts(target, moved, feet))
    moved.licence, moved.source = clip.licence, clip.source
    return moved


def recipe_for(family: str, action: str, clip: str, key: str, travels: bool) -> Recipe:
    """The family's own recipe for ``action`` with this clip as its source; a plain one where the family has none yet."""
    if family == "humanoid":
        return Recipe(action, f"{key}:{clip}", **person_clip(clip)[1])
    known = next((r for r in v3.RECIPES.get(family, {}).values() if r.action == action and not r.edit), None)
    gait = T.ACTIONS[action].locomotion and action not in ("fly_flap", "glide", "swim", "slither")
    if known is None:
        airborne = action in ("fly_flap", "glide", "swim")
        known = Recipe(action, clip, loop=action in LOOPS, walk=gait, airborne=airborne, lead="none" if action in LOOPS else "both",
                       checks=("no_glitch", "smooth") if airborne or action in ("run", "gallop", "die", "jump") else v3.GROUND,
                       travel=(0.4, 1.4) if airborne else None, altitude=(0.5, 1.5) if airborne else None)
    recipe = dataclasses.replace(known, source=f"{key}:{clip}", name="", levels=(), then="", plant=False, speed_words=bool(known.travel and known.speed_words))
    if clip.endswith("~trot"):                                 # made from a walk: it runs faster than one
        recipe = dataclasses.replace(recipe, retime=(0.52, 0.72), checks=("no_glitch", "smooth"), envelope=False)
    if travels:                                                # a captured animal carries its own path and its own speed
        recipe = dataclasses.replace(recipe, loop=False, walk=False, travel=None, retime=(0.95, 1.05), lead="none")
    return recipe


def mark_repeats(sources: list[Source], family: str, *, close_deg: float = 4.0) -> int:
    """Packs reuse one animation on several animals. Every clip is put on one body; two of the same action are one performance,
    named after the first, where no joint ever differs by three times ``close_deg``, or where they carry the same clip name and
    the whole body stays within ``close_deg`` on average (the same animation on another character's proportions). The average
    alone called KayKit's block, block attack and block hit one animation (16 December): a limb among thirty joints is lost."""
    body = make_rig(family, "L2", seed=1)
    kept: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    repeats = 0
    for source in sources:
        register(source)
        for name, action in source.actions.items():
            carry = source.reference.get("move") or (lambda *a: R.to_rig(*a[:4], airborne=a[4], plant=a[5])[0])
            clip = carry(source.reference, source.reference["clips"][name], body, family, True, False)
            curve = v3.resample(clip, 48).rotations
            bare = re.sub(r"^.*\|", "", name).lower()
            for reference, other_bare, other in kept.get(action, []):
                turn = np.degrees(2 * np.arccos(np.clip(np.abs((curve * other).sum(-1)), 0, 1)))
                alike = turn.mean() < close_deg and turn.max(0).mean() < 3 * close_deg
                if turn.max() < 3 * close_deg or (bare == other_bare and alike):
                    source.same_as[name] = reference
                    repeats += 1
                    break
            else:
                kept.setdefault(action, []).append((source.same_as.get(name) or f"{source.reference['rig']}:{name}", bare, curve))
    return repeats


def gait_of(spec, clip: MotionClip) -> str | None:
    """What a window of a real four-legged animal shows, from measurement alone; None where it is mixed or unclear."""
    import sys

    training = R.REPO / "resources" / "training"
    if str(training) not in sys.path:
        sys.path.insert(0, str(training))
    from forge_motion.exam_rules import _gait_rhythm

    h = body_scale(spec)
    p = clip_world(spec, clip)[..., :3, 3] / h
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    head = next(i for i, j in enumerate(spec.joints) if j.semantic == "head")
    ground = p[:, root, :2]
    seconds = (clip.frames - 1) / clip.fps
    way = p[:, head, :2] - ground
    yaw = np.degrees(np.unwrap(np.arctan2(way[:, 0], -way[:, 1])))
    smooth = np.stack([np.convolve(ground[:, a], np.ones(9) / 9, mode="valid") for a in (0, 1)], 1)
    pace = np.linalg.norm(np.diff(smooth, axis=0), axis=1) * clip.fps
    facing = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    ahead = float((np.diff(ground, axis=0) * facing[:-1]).sum() / max(np.abs(np.diff(ground, axis=0)).sum(), 1e-9))
    speed, spread = float(pace.mean()), float(pace.std() / max(pace.mean(), 1e-6))
    turned = float(yaw[-15:].mean() - yaw[:15].mean())
    rhythm = _gait_rhythm(spec, p)
    feet = [i for i, j in enumerate(spec.joints) if (j.semantic or "").startswith(("front_foot_", "back_foot_"))]
    if rhythm is None or len(feet) != 4:
        return None
    lift = p[:, feet, 2] - np.percentile(p[:, feet, 2], 3, axis=0)
    if int((lift.min(1) > 0.12).sum()) >= 4 and speed < 1.4 and float(np.ptp(p[:, root, 2])) > 0.25:
        return "jump"
    if speed < 0.10 and float(np.ptp(lift, axis=0).max()) < 0.06 and abs(turned) < 25:
        return "idle"
    if abs(turned) >= 80 and speed < 1.0:
        return "turn"
    body = np.convolve(p[:, root, 2], np.ones(15) / 15, mode="valid")
    if abs(turned) > 200 or spread > 0.55 or ahead < 0.5 or float(np.ptp(body)) > 0.14:       # it sat down, rose or leapt
        return None
    # Measured on a Labrador (15 December): its walk covers 1.3-1.8 body heights a second with the diagonal feet a quarter
    # cycle apart (correlation near 0); its trot brings them together (above 0.65). Between the two it is changing gait.
    # A gallop lands the two hind feet close together; a running trot keeps them half a cycle apart.
    diagonal, beside = rhythm["diagonal_corr"], rhythm["same_side_corr"]
    if clip_world(spec, clip)[:, root, 2, 2].min() < 0.6:                             # tipped more than 50 degrees: a roll or a fall
        return None
    lows = p[:, root, 2]
    if lows.min() < 0.72 * np.median(lows):                                           # it lay down or rolled over
        return None
    hind = [i for i, j in enumerate(spec.joints) if (j.semantic or "").startswith("back_foot_")]
    together = float(np.corrcoef(p[:, hind[0], 2], p[:, hind[1], 2])[0, 1])
    if speed > 2.4 and together > 0.15:
        return "gallop"
    if diagonal >= 0.65 and beside <= -0.4 and speed > 1.9:
        return "trot"
    if diagonal <= 0.35 and beside <= 0.2 and 0.4 < speed < 2.0:
        return "walk_forward"
    return None


def turned_deg(spec, clip: MotionClip) -> float:
    """How far the animal's heading changes over the clip, positive to its left."""
    p = clip_world(spec, clip)[..., :2, 3]
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    head = next(i for i, j in enumerate(spec.joints) if j.semantic == "head")
    way = p[:, head] - p[:, root]
    yaw = np.degrees(np.unwrap(np.arctan2(way[:, 0], -way[:, 1])))
    return float(yaw[-15:].mean() - yaw[:15].mean())


def capture_windows(raw: dict, *, rig: str, family: str, licence: str, step: int = 45, frames: int = v3.WINDOW) -> tuple[dict, dict[str, str]]:
    """A reference whose clips are the labelled windows of long captured takes, each turned to start facing -y."""
    from .. import creature_packs as C

    whole = C.make_reference(raw, rig=rig, family=family, licence=licence)
    spec = whole["spec"]
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    head = whole["roles"]["head"]
    at = next(i for i, j in enumerate(spec.joints) if j.joint_id == head)
    clips, actions = {}, {}
    for name, clip in whole["clips"].items():
        for start in range(0, clip.frames - frames + 1, step):
            rotations, path = clip.rotations[start:start + frames].copy(), clip.root_translation[start:start + frames].copy()
            part = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=path, name="", source="", licence=licence)
            world = clip_world(spec, part)[:15, :, :3, 3]
            way = (world[:, at, :2] - world[:, root, :2]).mean(0)
            angle = float(np.arctan2(-1.0, 0.0) - np.arctan2(way[1], way[0]))
            c, s = np.cos(angle), np.sin(angle)
            turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            part.rotations[:, root] = quat_multiply(matrix_to_quat(turn), part.rotations[:, root])
            part.root_translation = (path - np.array([path[0, 0], path[0, 1], 0.0])) @ turn.T
            action = gait_of(spec, part)
            if action is None:
                continue
            key = f"{name}@{start}"
            part.name, part.source = key, f"{rig}:{key}"
            clips[key], actions[key] = part, action
    return {**whole, "clips": clips}, actions


def kneeling(spec, clip: MotionClip, family: str) -> float:
    """How far the most folded pair of legs reaches, as a share of its length at rest: a body whose chest came out too low
    walks on its wrists, which the gait and contact checks do not see (contact sheets, 16 December)."""
    legs = find_legs(spec)
    if family not in ("quadruped", "dragon") or not legs:
        return 1.0
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    rest, world = rest_world(spec)[:, :3, 3], clip_world(spec, clip)[..., :3, 3]
    pairs: dict[str, list[float]] = {}
    for leg in legs:
        a, b = index[leg.upper], index[leg.effector]
        share = np.linalg.norm(world[:, a] - world[:, b], axis=1) / max(np.linalg.norm(rest[a] - rest[b]), 1e-9)
        pairs.setdefault(leg.group.replace("_l", "").replace("_r", ""), []).append(float(np.median(share)))
    return min(float(np.mean(v)) for v in pairs.values())


ON_THE_FLOOR = ("die", "get_up", "lie", "crawl", "sit", "stand_up", "dodge")


def onto_the_floor(spec, clip: MotionClip, *, clear: float = 0.04) -> MotionClip:
    """Each frame's body down on the floor: a round game character lies with its hips a third of its height up, and a body of
    ours in the same pose hung in the air (contact sheets, 16 December). Lowered smoothly, never below ``clear`` body heights."""
    low = clip_world(spec, clip)[..., 2, 3].min(axis=1)
    gap = np.maximum(low - clear * body_scale(spec), 0.0)
    half = max(1, round(0.2 * clip.fps))
    padded = np.pad(gap, 2 * half, mode="edge")
    least = np.array([padded[i:i + 2 * half + 1].min() for i in range(len(padded) - 2 * half)])
    window = np.hanning(2 * half + 3)[1:-1]
    root = clip.root_translation.copy()
    root[:, 2] -= np.convolve(least, window / window.sum(), mode="valid")
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations, root_translation=root, name=clip.name, source=clip.source, licence=clip.licence)


def hangs(spec, clip: MotionClip, action: str) -> str:
    """Why a lying or crawling body is not on the floor, or "". A dead or sleeping body has its hips on the ground; a crawler has an
    arm and a leg there. One that fails carries a smaller body's pose: the hands or feet prop it up."""
    h = body_scale(spec)
    z = clip_world(spec, clip)[..., 2, 3] / h
    hips = z[:, next(i for i, j in enumerate(spec.joints) if j.parent_id is None)]
    if action in ("die", "lie") and hips[-10:].mean() > 0.2:
        return f"ends with the hips {hips[-10:].mean():.2f} above the floor"
    if action == "get_up" and hips[:10].mean() > 0.2:
        return f"starts with the hips {hips[:10].mean():.2f} above the floor"
    if action == "crawl":
        for part, names in (("arms", ("lower_arm", "hand")), ("legs", ("calf", "foot", "toe"))):
            low = z[:, [i for i, j in enumerate(spec.joints) if (j.semantic or "").rsplit("_", 1)[0] in names]].min(axis=1)
            if np.median(low) > 0.09:
                return f"crawls with the {part} {np.median(low):.2f} above the floor"
    return ""


KNEELS = {"walk_forward": 0.80, "trot": 0.76, "idle": 0.80, "eat": 0.72, "gallop": 0.66, "roar": 0.75, "hit_react": 0.72, "bite": 0.72}


def _variant(job: tuple) -> dict:
    """One window: made, judged and written. Runs in a worker process, so it returns plain data."""
    out, family, source, clip_name, action, rig_id, split, spec, native, seed = job
    register(source)
    out = Path(out)
    rng = np.random.default_rng(seed)
    recipe = recipe_for(family, action, clip_name, source.key, source.travels)
    idle = source.idle or min((n for n, a in source.actions.items() if a == "idle"), key=len, default="")
    if idle and recipe.lead != "none":                         # "Armature|Idle": without it a one-shot froze in its last pose
        recipe = dataclasses.replace(recipe, idle=f"{source.key}:{idle}")
    if family == "humanoid" and action == "crawl" and source.key.startswith("zombie"):
        recipe = dataclasses.replace(recipe, style="zombie")
    clip_id = f"{rig_id}-{source.key}-{action}-{re.sub(r'[^A-Za-z0-9]+', '', clip_name)[-18:]}-{seed % 1000}"
    reference = {source.key: source.reference}
    body = source.reference["spec"] if native else spec
    try:
        clip, params = v3.make_variant(recipe, reference, body, family, rng, {})
        if family == "humanoid" and action in ON_THE_FLOOR:
            clip = onto_the_floor(body, clip)
        ok, reasons, numbers = v3.accept(recipe, body, clip, family, params)
        reach = kneeling(body, clip, family)
        numbers["leg_reach"] = round(reach, 3)
        floats = hangs(body, clip, action) if family == "humanoid" else ""
        if floats:
            ok, reasons = False, [*reasons, floats]
        if not native and reach < KNEELS.get(action, 0.0):
            ok, reasons = False, [*reasons, f"kneels: a pair of legs reaches {reach:.2f} of its length"]
    except Exception as error:                                 # a failed variant is a rejection with its reason
        return {"ok": False, "id": clip_id, "action": action, "rig": rig_id, "source": source.reference["rig"], "clip": clip_name,
                "reasons": [f"error: {type(error).__name__}: {str(error)[:160]}"]}
    if not ok:
        return {"ok": False, "id": clip_id, "action": action, "rig": rig_id, "source": source.reference["rig"], "clip": clip_name, "reasons": reasons}
    text = v3.caption(family, recipe, params)
    if source.travels:
        turned = turned_deg(body, clip)
        params["turned_deg"] = round(turned, 1)
        verb = "" if action != "turn" or abs(turned) >= v3.TURN_AROUND_DEG else "turns"
        text = T.caption(family, action, direction="forward" if T.ACTIONS[action].locomotion else "", turn_deg=turned if abs(turned) > 45 else 0.0, verb=verb)
        text = text.replace(" turns, turning ", " turns ")
    path = out / "accepted" / family / action / f"{clip_id}.npz"
    sha = v3._write(path, body, clip, family, action, clip_id, rig_id, split, text)
    row = v3._row(out, path, sha, family, action, clip_id, rig_id, split, text, params, numbers)
    row["rights"] = {**source.rights, "item_id": clip_id}
    row["motion_sha256"] = v3.motion_fingerprint(clip)
    row["lineage"]["generator"] = "synth.packs"
    if clip_name in source.same_as:                            # one animation shipped on several animals is one performance
        row["lineage"]["reference"] = source.same_as[clip_name]
    if clip_name.endswith("~trot"):                            # it shares its walk's split: both show the same legs
        row["lineage"]["params"]["hold"] = f"{source.reference['rig']}:{clip_name.removesuffix('~trot')}"
    if source.travels:                                         # a captured take is one performance, however many windows it gives
        row["lineage"]["reference"] = f"{source.reference['rig']}:{clip_name.split('@')[0]}"
    if family == "humanoid":                                   # held items, body, movement qualities, as D7's rows
        fields = v3.character_fields(family, recipe, params, v3.body_of(rig_id), body, clip, clip_id)
        row["text"]["persona_captions"] = fields.pop("persona_captions")
        row.update(fields)
    if native:
        row["source_style"] = "mocap" if source.travels else "keyframed"
        named = [text.replace(T.FAMILY_SUBJECT[family], source.subject, 1)]
        row["text"]["persona_captions"] = named + wordings(text, family, action, 5, seed=seed, subjects=(source.subject, "The" + source.subject[source.subject.index(" "):]))
    return {"ok": True, "row": row}


def build(out: Path, family: str, sources: list[Source], *, rigs: int = 60, per_clip: int = 6, native_per_clip: int = 2, seed: int = 11,
          first_seed: int = 1200, held: tuple[str, ...] = (), workers: int = 1, log=print) -> dict:
    """Every source clip on ``per_clip`` generated rigs and ``native_per_clip`` times on its own skeleton.

    ``held``: creatures whose own skeletons go to test, so the exam meets a body it never trained on."""
    out = Path(out)
    if (out / "accepted").exists():                            # a build replaces the last one's windows
        import shutil

        shutil.rmtree(out / "accepted")
    rng = np.random.default_rng(seed)
    generated = v3.rigs_for(family, rigs, first_seed)
    if family == "arthropod":                                  # L1 legs end at the tibia: no foot to plant (v3's walk recipe)
        generated = [g for g in generated if v3.level_of(g[0]) != "L1"]
    jobs, n = [], 0
    for source in sources:
        split = "test" if source.key in held else "train"
        for clip_name, action in source.actions.items():
            for _ in range(native_per_clip if source.reference.get("tidy", True) else 0):
                jobs.append((str(out), family, source, clip_name, action, f"{family}-own-{source.key}", split, None, True, seed * 1_000_003 + n))
                n += 1
            for pick in rng.choice(len(generated), min(per_clip, len(generated)), replace=False):
                rig_id, rig_split, spec = generated[int(pick)]
                jobs.append((str(out), family, source, clip_name, action, rig_id, rig_split, spec, False, seed * 1_000_003 + n))
                n += 1
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_variant, jobs, chunksize=4))
    else:
        results = [_variant(job) for job in jobs]
    rows, rejected, seen = [], [], set()
    for result in results:
        if result["ok"]:
            key = (result["row"]["rig_id"], result["row"]["motion_sha256"])
            if key in seen:                                    # the same motion on the same body is not a variant
                path = out / result["row"]["file"]
                path.unlink(missing_ok=True)
                continue
            seen.add(key)
            rows.append(result["row"])
        else:
            rejected.append(result)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "rejected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejected), encoding="utf-8")
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for row in rows:
        if row["group_id"] not in splits[row["split"]]:
            splits[row["split"]].append(row["group_id"])
    (out / "splits.json").write_text(json.dumps({**splits, "version": "packs-rig-holdout"}, indent=1), encoding="utf-8")
    counts: dict[str, list[int]] = {}
    for result in results:
        action = result["row"]["action"] if result["ok"] else result["action"]
        cell = counts.setdefault(action, [0, 0])
        cell[0 if result["ok"] else 1] += 1
    reasons: dict[str, int] = {}
    for r in rejected:
        for reason in r["reasons"]:
            reasons[reason.split(" (")[0][:60]] = reasons.get(reason.split(" (")[0][:60], 0) + 1
    summary = {"family": family, "accepted": len(rows), "rejected": len(rejected), "by_action": {k: {"accepted": v[0], "rejected": v[1]} for k, v in counts.items()},
               "performances": len({r["lineage"]["reference"] for r in rows}), "creatures": sorted({s.key for s in sources}), "rejection_reasons": reasons}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if not (out / "status.json").exists():
        (out / "status.json").write_text(json.dumps({"status": "needs_curation", "dataset_version": "packs-v1", "open_items": ["reviewer look at review/"]}, indent=1), encoding="utf-8")
    log(json.dumps({k: summary[k] for k in ("family", "accepted", "rejected", "performances", "by_action", "rejection_reasons")}))
    return summary


__all__ = ["Source", "build", "clip_actions", "recipe_for", "register", "body_scale", "make_rig"]
