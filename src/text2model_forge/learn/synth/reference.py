"""D6 v3: real artist animation as the seed of synthetic motion (``docs/data-curation-plan.md`` 11A item 13).

A reference clip is hand-made animation of something that resembles the target (Mesh2Motion's CC0 dragon for
dragons, its fox for quadrupeds, ...). This module reads such a rig from its ``.blend`` (Blender, headless), keeps
the bones that deform the mesh, names them by the role they play on our template rigs (``ROLE_MAPS``), and moves
any clip onto any rig of the family through ``articulation.retarget`` (bone directions, rest poses aligned). The
engine's edit mode (``synth.engine``, ``base`` + ``edits``) then varies the clip in code, and ``synth.v3`` accepts
or rejects each variant by measurement.

Every clip keeps its source file, its hash and its licence; a source without a recorded licence is refused.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from ...articulation.blend_import import load_export
from ...articulation.contracts import ArticulationSpec
from ...articulation.ik import detect_contacts, plant_contacts
from ...articulation.motion import MotionClip, clip_world, rest_world
from ...articulation.retarget import retarget

REPO = Path(__file__).resolve().parents[4]
BLENDER = REPO / "runtime" / "tools" / "blender-4.5.17-windows-x64" / "blender.exe"
ADAPTER = REPO / "resources" / "adapters" / "articulation_blend_export.py"
APPEND = REPO / "resources" / "adapters" / "blend_append_actions.py"
FPS = 30.0

# Template semantic -> source bone, per reference rig. The source bones are Mesh2Motion's deform bones; a template
# joint whose role the source lacks follows its parent. Where the source has fewer bones than the template (neck,
# spine), neighbouring template joints share a source bone.
ROLE_MAPS: dict[str, dict[str, str]] = {
    "mesh2motion/dragon": {
        "pelvis": "hips", "spine_01": "spine_0", "spine_02": "spine_0", "chest": "spine_1",
        "neck_01": "spine_2", "neck_02": "spine_3", "neck_03": "spine_3", "neck_04": "spine_4", "head": "head",
        "jaw": "mouth_lower",
        **{f"{t}_{s}": f"{b}_{s}" for s in "lr" for t, b in (("front_toe", "front_toes"), ("back_toe", "back_toes"))},
        **{f"{t}_{s}": f"{b}_{s}" for s in "lr" for t, b in (
            ("front_shoulder", "front_leg_collar"), ("front_upper_leg", "front_leg"), ("front_lower_leg", "front_ankle"),
            ("front_foot", "front_foot"), ("back_thigh", "back_leg"), ("back_calf", "back_ankle"), ("back_foot", "back_foot"),
            # The template's hand bone runs to its digit fan and carries most of its span; Mesh2Motion's span is in its
            # long finger (wing_4, wing_5), which folds back while wing_3 (a short metacarpal) stays out. So the hand
            # follows the finger's base, and the digits follow bones below it (reviewer, 7 December: with the hand on
            # wing_3 the folded walking wing came out twice as wide as the source's).
            ("wing_shoulder", "shoulder"), ("wing_upper", "wing_1"), ("wing_fore", "wing_2"), ("wing_hand", "wing_4"),
            ("wing_digit_4_01", "wing_5"), ("wing_digit_3_01", "wing_feather_5_0"), ("wing_digit_2_02", "wing_feather_5_1"),
            ("wing_digit_4_02", "wing_tip"))},
    },
}


def _sided(pairs: tuple[tuple[str, str], ...], sides: tuple[tuple[str, str], ...] = (("l", "l"), ("r", "r"))) -> dict[str, str]:
    """Template ``<role>_<side>`` -> source ``<bone>_<side>`` for both sides (source suffixes may be ``L``/``R``)."""
    return {f"{t}_{ts}": f"{b}_{bs}" for ts, bs in sides for t, b in pairs}


ROLE_MAPS.update({
    # Quadrupeds: Mesh2Motion's fox (also its cat, dog and panda meshes) and horse.
    "mesh2motion/fox": {
        "pelvis": "hips", "spine_01": "spine_1", "spine_02": "spine_2", "chest": "spine_3", "neck_01": "spine_4",
        "neck_02": "spine_5", "head": "head", "jaw": "mouth",
        **_sided((("ear", "ear_1"), ("front_shoulder", "front_leg_shoulder"), ("front_upper_leg", "front_leg_upper"),
                  ("front_lower_leg", "front_leg_lower"), ("front_foot", "front_leg_ankle"), ("front_toe", "front_leg_foot"),
                  ("back_thigh", "back_leg_upper"), ("back_calf", "back_leg_lower"), ("back_foot", "back_leg_ankle"),
                  ("back_toe", "back_leg_foot"))),
    },
    "mesh2motion/horse": {
        "pelvis": "hips", "spine_01": "spine_1", "spine_02": "spine_2", "chest": "spine_3", "neck_01": "spine_5",
        "neck_02": "spine_6", "head": "head", "jaw": "mouth",
        **_sided((("ear", "ear_1"), ("front_shoulder", "front_scapula"), ("front_upper_leg", "front_humerus"),
                  ("front_lower_leg", "front_leg_upper"), ("front_foot", "front_leg_lower"), ("front_toe", "front_leg_ankle"),
                  ("back_thigh", "back_leg_upper"), ("back_calf", "back_leg_lower"), ("back_foot", "back_leg_ankle"),
                  ("back_toe", "back_leg_foot"))),
    },
    # Mesh2Motion's iguana (8 December): a sprawling reptile, its limbs named as the fox's; its dewlap and nose follow
    # the head. Its splayed legs carry over to a lizard-shaped Forge quadruped, since a retarget takes the source posture.
    "mesh2motion/iguana": {
        "pelvis": "hips", "spine_01": "spine_1", "spine_02": "spine_2", "chest": "spine_3", "neck_01": "spine_4",
        "neck_02": "spine_5", "head": "head", "jaw": "mouth",
        **_sided((("front_shoulder", "front_leg_shoulder"), ("front_upper_leg", "front_leg_upper"),
                  ("front_lower_leg", "front_leg_lower"), ("front_foot", "front_leg_ankle"), ("front_toe", "front_leg_foot"),
                  ("back_thigh", "back_leg_upper"), ("back_calf", "back_leg_lower"), ("back_foot", "back_leg_foot"),
                  ("back_toe", "back_leg_toe"))),
    },
    "mesh2motion/bird": {
        "pelvis": "hips", "chest": "spine_1", "neck_01": "spine_2", "neck_02": "spine_2", "neck_03": "spine_3",
        "neck_04": "spine_3", "head": "head", "jaw": "mouth_lower",
        **_sided((("wing_shoulder", "wing_1"), ("wing_upper", "wing_2"), ("wing_fore", "wing_3"), ("wing_hand", "wing_4"),
                  ("wing_tip", "wing_5"), ("thigh", "UpperLeg"), ("calf", "LowerLeg"), ("foot", "AnkleLeg"), ("toe", "Foot")),
                 sides=(("l", "L"), ("r", "R"))),
    },
    "mesh2motion/snake": {"jaw": "mouth"},                 # the body is one chain (CHAINS)
    # Mesh2Motion's shark: its root is behind the head, like ours; the body and tail are one chain (CHAINS).
    "mesh2motion/shark": {"pelvis": "pelvis", "head": "head", "jaw": "mouth_1",
                          # Fin roots to fin roots: a joint with two mapped children is aligned by their positions.
                          **_sided((("fin_front", "front_fin_0"), ("fin_front_tip", "front_fin_1"),
                                    ("fin_back", "back_fin_0"), ("fin_back_tip", "back_fin_1")))},
    # Mesh2Motion's human (D7.1, 7 December): 250 clips with weapons, props and character styles. Its skeleton is
    # the game-standard one, so every role has a bone; the jaw and eyes, which it lacks, follow the head.
    "mesh2motion/human": {
        "pelvis": "pelvis", "spine_01": "spine_01", "spine_02": "spine_02", "chest": "spine_03", "neck": "neck_01",
        "head": "head",
        **_sided((("clavicle", "clavicle"), ("upper_arm", "upperarm"), ("lower_arm", "lowerarm"), ("hand", "hand"),
                  ("thigh", "thigh"), ("calf", "calf"), ("foot", "foot"), ("toe", "ball"))
                 + tuple((f"{finger}_{k:02d}", f"{finger}_{k:02d}") for finger in ("thumb", "index", "middle", "ring", "pinky")
                         for k in (1, 2, 3))),
    },
    # Mesh2Motion's kaiju: its arms are named front legs, and a socket bone (back_leg_pelvis) sits between the hips and
    # each thigh; the template's thigh starts at the kaiju's upper leg, so the socket is left out.
    "mesh2motion/kaiju": {
        "pelvis": "hips", "spine_01": "spine_1", "spine_02": "spine_2", "chest": "spine_3", "neck_01": "spine_4",
        "neck_02": "spine_5", "head": "head", "jaw": "mouth",
        **_sided((("clavicle", "front_leg_shoulder"), ("upper_arm", "front_leg_upper"), ("lower_arm", "front_leg_lower"),
                  ("hand", "hand"), ("thigh", "back_leg_upper"), ("calf", "back_leg_lower"), ("ankle", "back_leg_ankle"),
                  ("foot", "back_leg_foot"), ("toe", "back_leg_toe_1"))),
    },
    # 100STYLE's performer (D2.1 windows) on a kaiju (data plan 11D, "The kaiju's 100STYLE mapping"): human thigh and
    # knee drive the kaiju's thigh and calf, the human foot its ankle (the hock) and the toe its foot, so the kaiju walks
    # on its toes as a person on the balls of the feet. The tail has no human source: it keeps its rest and sways.
    "100style/human": {
        "pelvis": "Hips", "spine_01": "Chest", "spine_02": "Chest2", "chest": "Chest3", "neck_01": "Neck", "head": "Head",
        **{f"{role}_{side}": f"{prefix}{bone}" for side, prefix in (("l", "Left"), ("r", "Right"))
           for role, bone in (("clavicle", "Collar"), ("upper_arm", "Shoulder"), ("lower_arm", "Elbow"), ("hand", "Wrist"),
                              ("thigh", "Hip"), ("calf", "Knee"), ("ankle", "Ankle"), ("foot", "Toe"))},
    },
    "mesh2motion/spider": {
        "pelvis": "spine_1", "head": "head", "abdomen": "tail_1",
        **_sided((("mandible", "teeth"),) + tuple(
            (f"leg_{n}_{part}", f"leg_{letter}_{k}") for n, letter in enumerate("abcd", start=1)
            for part, k in (("coxa", 1), ("femur", 2), ("tibia", 3), ("tarsus", 3)))),
    },
})
# Chains mapped by position along them, whatever their joint counts. Each entry is (target order, source chain): the
# target order lists semantics or patterns (a pattern's matches sorted by their number, "desc" to reverse), and the
# template joints in that order share out the source bones in proportion (a 10-bone tail on a 7-bone source tail).
CHAINS: dict[str, list[tuple[list[tuple[str, str]], list[str]]]] = {
    "mesh2motion/dragon": [([(r"tail_\d+", "asc")], ["tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_tip"])],
    "mesh2motion/fox": [([(r"tail_\d+", "asc")], ["tail_1", "tail_2", "tail_3", "tail_4", "tail_tip"])],
    "mesh2motion/horse": [([(r"tail_\d+", "asc")], ["tail_1", "tail_2", "tail_3", "tail_4", "tail_leaf"])],
    "mesh2motion/bird": [([(r"tail_\d+", "asc")], ["tail_1", "tail_2", "tail_3", "tail_tip"])],
    "mesh2motion/iguana": [([(r"tail_\d+", "asc")], [f"tail_{n}" for n in range(1, 9)] + ["tail_tip"])],
    # Head to tail: the template's neck runs from its root towards the head, so it is listed in reverse.
    "mesh2motion/snake": [([("head", ""), (r"neck_\d+", "desc"), ("pelvis", ""), (r"spine_\d+", "asc")],
                           ["head", "neck"] + [f"tail{n:02d}" for n in range(1, 21)] + ["tail_tip"])],
    "mesh2motion/spider": [([(r"abdomen", "")], ["tail_1"])],
    "mesh2motion/shark": [([(r"tail_\d+", "asc")], [f"tail_{n}" for n in range(1, 9)] + ["tail_tip"])],
    "mesh2motion/kaiju": [([(r"tail_\d+", "asc")], ["tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_tip"])],
}
# Reference rigs moved rest-relative (``retarget(relative=True)``), by target family: a person driving a kaiju keeps the
# kaiju's lean. Only there: onto a person, rest-relative turns from 100STYLE's T-pose kept the target's hanging arms
# where the source held them forward or out (reviewer, 10 December: a zombie's arms hung, a heavyset walk lost its
# spread), so person to person is aligned by bone directions.
RELATIVE_RIGS = {("100style/human", "kaiju")}
# Families whose length, not height, sets their scale (``rigs.body_scale``): their root path scales by body length.
LENGTH_FAMILIES = ("serpent", "arthropod", "marine")


def export_blend(path: Path, out: Path, *, append: list[Path] | tuple[Path, ...] = (), blender: Path = BLENDER,
                 timeout: float = 1800.0) -> Path:
    """Blender's export of a rigged ``.blend`` (``articulation_blend_export.py``) to ``out``.

    ``append`` names animation files whose actions are played on this rig (``blend_append_actions.py``): Mesh2Motion's
    animation files link their rig from the author's own disk, so the rig file itself is opened and their actions
    are added to it."""
    import os

    out = Path(out)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [str(blender), "--background", str(path)]
    if append:
        command += ["--python", str(APPEND)]
    command += ["--python", str(ADAPTER), "--", "--out", str(out)]
    env = {**os.environ, "APPEND_ACTIONS_FROM": ";".join(str(Path(p)) for p in append)}
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False, env=env)
    if not out.exists():
        raise RuntimeError(f"Blender export of {Path(path).name} failed ({result.returncode}): {result.stderr[-1500:]}")
    return out


def deform_only(export: Path, out: Path, *, drop: tuple[str, ...] = ("root",), skip_actions: tuple[str, ...] = ("RIG_",)) -> Path:
    """The export with only the bones that deform the mesh, each parented to its nearest kept ancestor.

    ``drop`` removes deform bones that only carry the rig (Mesh2Motion's ground-level ``root``): the hips become the
    root, so the body's path is the root's. Helper actions (``RIG_*``) are left out."""
    export, out = Path(export), Path(out)
    data = np.load(export, allow_pickle=False)
    sidecar = json.loads(export.with_suffix(".json").read_text(encoding="utf-8"))
    names = [str(n) for n in data["bone_names"]]
    parents = [int(p) for p in data["bone_parents"]]
    keep = [b for b, name in enumerate(names) if bool(data["bone_deform"][b]) and name not in drop]
    new_index = {b: n for n, b in enumerate(keep)}

    def kept_parent(b: int) -> int:
        p = parents[b]
        while p >= 0 and p not in new_index:
            p = parents[p]
        return new_index[p] if p >= 0 else -1

    actions = [a for a in sidecar.get("actions", []) if not a["name"].startswith(skip_actions)]
    arrays = {"vertices": data["vertices"], "faces": data["faces"], "fps": data["fps"],
              "bone_names": np.array([names[b] for b in keep]), "bone_parents": np.array([kept_parent(b) for b in keep]),
              "bone_heads": data["bone_heads"][keep], "bone_tails": data["bone_tails"][keep],
              "bone_rest": data["bone_rest"][keep], "bone_deform": data["bone_deform"][keep],
              "weights": data["weights"][:, keep]}
    for action in actions:
        arrays[action["key"]] = data[action["key"]][:, keep]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps({**sidecar, "actions": actions, "deform_only": True,
                                                    "dropped": list(drop)}, indent=1), encoding="utf-8")
    return out


def load_reference(blend: Path, *, rig: str, family: str, licence: str, workdir: Path,
                   animations: list[Path] | tuple[Path, ...] = (), blender: Path = BLENDER) -> dict:
    """The reference rig (template roles as semantics) and its clips at 30 fps.

    ``blend`` is the rig file; ``animations`` are files whose actions play on it (see ``export_blend``)."""
    if not licence:
        raise ValueError("record the reference's licence before importing it (rule 1.2)")
    role_map = ROLE_MAPS[rig]
    blend = Path(blend)
    raw = export_blend(blend, Path(workdir) / f"{blend.stem}.export.npz", append=animations, blender=blender)
    lean = deform_only(raw, Path(workdir) / f"{blend.stem}.deform.npz")
    loaded = load_export(lean, family=family)
    role_of = {bone: role for role, bone in role_map.items()}
    chained = {bone for _, chain in CHAINS.get(rig, []) for bone in chain}
    missing = sorted((set(role_map.values()) | chained) - {j.joint_id for j in loaded["spec"].joints})
    if missing:
        raise ValueError(f"{blend.name}: role-map bones missing from the rig: {missing}")
    # Several template roles can share one source bone (a short spine); the source bone takes the first role, and the
    # retargeter's explicit map (``role_mapping``) carries the shared ones.
    joints = [j.model_copy(update={"semantic": role_of.get(j.joint_id)}) for j in loaded["spec"].joints]
    spec = loaded["spec"].model_copy(update={"joints": joints})
    clips = {}
    for name, clip in loaded["clips"].items():
        clip = clip.resampled(FPS) if abs(clip.fps - FPS) > 1e-6 else clip
        clip = repair_pops(trim_pops(clip))
        clip.licence = licence
        clip.source = f"{rig}:{blend.name}:{name}"
        clips[name] = clip
    return {"spec": spec, "clips": clips, "rig": rig, "source_sha256": loaded["sidecar"].get("source_sha256"),
            "fps_source": loaded["fps"]}


def load_reference_exports(leans: list[Path], *, rig: str, family: str, licence: str) -> dict:
    """``load_reference`` from Blender exports already made (``deform_only`` files of one rig, clips split over several
    files, as Mesh2Motion's 250 human clips are exported in batches). Every file must hold the same skeleton."""
    if not licence:
        raise ValueError("record the reference's licence before importing it (rule 1.2)")
    if not leans:
        raise ValueError(f"{rig}: no exports given")
    role_map = ROLE_MAPS[rig]
    role_of = {bone: role for role, bone in role_map.items()}
    spec, clips, hashes, fps = None, {}, [], None
    for lean in sorted(Path(p) for p in leans):
        loaded = load_export(lean, family=family)
        bones = [(j.joint_id, j.parent_id) for j in loaded["spec"].joints]
        if spec is None:
            spec, first_bones, fps = loaded["spec"], bones, loaded["fps"]
            missing = sorted(set(role_map.values()) - {j for j, _ in bones})
            if missing:
                raise ValueError(f"{lean.name}: role-map bones missing from the rig: {missing}")
        elif bones != first_bones:
            raise ValueError(f"{lean.name}: a different skeleton from the first export")
        hashes.append(loaded["sidecar"].get("source_sha256") or "")
        for name, clip in loaded["clips"].items():
            clip = clip.resampled(FPS) if abs(clip.fps - FPS) > 1e-6 else clip
            clip = repair_pops(trim_pops(clip))
            clip.licence = licence
            clip.source = f"{rig}:{lean.name}:{name}"
            clips[name] = clip
    spec = spec.model_copy(update={"joints": [j.model_copy(update={"semantic": role_of.get(j.joint_id)}) for j in spec.joints]})
    digest = hashlib.sha256("|".join(hashes).encode()).hexdigest()
    return {"spec": spec, "clips": clips, "rig": rig, "source_sha256": digest, "fps_source": fps}


def role_mapping(rig: str, target: ArticulationSpec) -> dict[str, str]:
    """Target joint id -> source joint id: role semantics first, then chains shared out by position along them."""
    import re

    role_map = ROLE_MAPS[rig]
    mapping = {j.joint_id: role_map[j.semantic] for j in target.joints if j.semantic in role_map}

    def number(semantic: str) -> int:
        digits = re.findall(r"\d+", semantic)
        return int(digits[-1]) if digits else 0

    for order, source_chain in CHAINS.get(rig, []):
        chain: list[str] = []
        for pattern, direction in order:
            found = [j for j in target.joints if j.semantic and re.fullmatch(pattern, j.semantic)]
            found.sort(key=lambda j: number(j.semantic), reverse=direction == "desc")
            chain += [j.joint_id for j in found]
        for k, joint_id in enumerate(chain):
            position = k * (len(source_chain) - 1) / max(len(chain) - 1, 1)
            mapping[joint_id] = source_chain[round(position)]
    return mapping


def feet_of(spec: ArticulationSpec, family: str) -> list[str]:
    """Each leg's end effector (``rigs.legs``): feet, paws, a spider's tarsi. None for a serpent."""
    from .rigs import legs

    try:
        return [leg.effector for leg in legs(spec)]
    except (ValueError, KeyError):
        return []


def soles_of(spec: ArticulationSpec, family: str) -> list[str]:
    """The feet and every joint below them (toes): what stands on the ground."""
    children = spec.children()
    out, stack = [], list(feet_of(spec, family))
    while stack:
        joint = stack.pop()
        out.append(joint)
        stack.extend(children.get(joint, []))
    return out


def trim_pops(clip: MotionClip, *, max_deg: float = 30.0, ends: int = 4) -> MotionClip:
    """Drop up to ``ends`` frames at either end whose step to the next frame turns a joint more than ``max_deg``.

    Hand-keyed files can hold a stray key just before their first frame (Mesh2Motion's take-off turns a knee 140
    degrees between frames 0 and 1)."""
    dots = np.abs(np.sum(clip.rotations[1:] * clip.rotations[:-1], axis=-1)).clip(0, 1)
    step = np.degrees(2 * np.arccos(dots)).max(axis=1)              # (T-1,) the largest joint turn per step
    first, last = 0, clip.frames
    while first < ends and first < len(step) and step[first] > max_deg:
        first += 1
    while clip.frames - last < ends and last - 2 >= first and step[last - 2] > max_deg:
        last -= 1
    if first == 0 and last == clip.frames:
        return clip
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[first:last],
                      root_translation=clip.root_translation[first:last], name=clip.name, source=clip.source,
                      licence=clip.licence)


def repair_pops(clip: MotionClip, *, max_deg: float = 45.0, half_width: int = 3) -> MotionClip:
    """Ease a joint's sudden turn inside a clip (a hand-keyed flip: Mesh2Motion's take-off turns a hind foot 134 degrees
    between two frames) over ``half_width`` frames each side, by slerp between the frames around it."""
    from ...articulation.motion import quat_slerp

    rotations = clip.rotations.copy()
    for k in range(rotations.shape[1]):
        dots = np.abs(np.sum(rotations[1:, k] * rotations[:-1, k], axis=-1)).clip(0, 1)
        for t in np.flatnonzero(np.degrees(2 * np.arccos(dots)) > max_deg):
            a, b = max(0, t - half_width), min(clip.frames - 1, t + 1 + half_width)
            w = np.linspace(0.0, 1.0, b - a + 1)
            rotations[a:b + 1, k] = quat_slerp(np.tile(rotations[a, k], (len(w), 1)), np.tile(rotations[b, k], (len(w), 1)), w)
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations,
                      root_translation=clip.root_translation, name=clip.name, source=clip.source, licence=clip.licence)


def leg_joints(spec: ArticulationSpec, family: str) -> list[str]:
    """Every joint two-bone planting can turn: each leg's effector, the two bones above it and the joints below it."""
    parents = {j.joint_id: j.parent_id for j in spec.joints}
    children = spec.children()
    out: list[str] = []
    for foot in feet_of(spec, family):
        chain, joint = [foot], parents.get(foot)
        for _ in range(2):
            if joint is None:
                break
            chain.append(joint)
            joint = parents.get(joint)
        stack = list(children.get(foot, []))
        while stack:
            child = stack.pop()
            chain.append(child)
            stack.extend(children.get(child, []))
        out.extend(j for j in chain if j not in out)
    return out


def repair_snaps(clip: MotionClip, joint_ids: list[str], *, min_deg: float = 20.0, ratio: float = 3.0,
                 half_width: int = 3) -> MotionClip:
    """Ease the frames where a joint turns far faster than it usually does in this clip.

    Planting a stance foot with two-bone IK can straighten a knee in one or two frames when the lock point sits at the
    edge of the leg's reach (board review, 9 December: walk_cautious turned the knee 17 then 43 degrees, under
    ``repair_pops``' 50). A frame is a snap when its step exceeds ``min_deg`` and ``ratio`` times the joint's 90th
    percentile step, so a gallop or a kick, fast all through, keeps its motion."""
    from ...articulation.motion import quat_slerp

    if clip.frames < 3:
        return clip
    rotations = clip.rotations.copy()
    for joint_id in joint_ids:
        if joint_id not in clip.joint_ids:
            continue
        k = clip.joint_ids.index(joint_id)
        steps = np.degrees(2 * np.arccos(np.abs(np.sum(rotations[1:, k] * rotations[:-1, k], axis=-1)).clip(0, 1)))
        limit = max(min_deg, ratio * float(np.percentile(steps, 90)))
        snaps = np.flatnonzero(steps > limit)
        if not len(snaps):
            continue
        groups, start = [], snaps[0]
        for previous, t in zip(snaps[:-1], snaps[1:]):
            if t - previous > half_width:
                groups.append((start, previous))
                start = t
        groups.append((start, snaps[-1]))
        for first, last in groups:
            a, b = max(0, first - half_width), min(clip.frames - 1, last + 1 + half_width)
            w = np.linspace(0.0, 1.0, b - a + 1)
            w = w * w * (3 - 2 * w)
            rotations[a:b + 1, k] = quat_slerp(np.tile(rotations[a, k], (len(w), 1)),
                                               np.tile(rotations[b, k], (len(w), 1)), w)
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations,
                      root_translation=clip.root_translation, name=clip.name, source=clip.source, licence=clip.licence)


def lift_tail(spec: ArticulationSpec, clip: MotionClip, *, clearance_h: float = 0.01, max_deg: float = 60.0) -> MotionClip:
    """Raise a tail that would go through the ground, by the smallest equal pitch on every tail joint, per frame.

    A template tail that is longer or lower than the reference's ends below the ground when it takes the reference's
    angles; the angle per frame is smoothed over 0.3 s so the correction never pops."""
    import re

    from .engine import Builder
    from .rigs import body_scale

    tail = [j.joint_id for j in spec.joints if j.semantic and re.fullmatch(r"tail_\d+", j.semantic)]
    if not tail:
        return clip
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    rows = [index[t] for t in tail]
    floor = clearance_h * body_scale(spec)

    def lowest(angle: float, sign: float) -> np.ndarray:
        builder = Builder(spec, clip.frames, clip.fps)
        builder.load(clip)
        for joint in tail:
            builder.rotate(joint, "pitch", np.full(clip.frames, sign * angle))
        return clip_world(spec, builder.clip())[:, rows, 2, 3].min(axis=1)

    base = lowest(0.0, 1.0)
    if base.min() >= floor:
        return clip
    sign = 1.0 if lowest(10.0, 1.0).mean() > lowest(10.0, -1.0).mean() else -1.0
    grid = np.arange(0.0, max_deg + 1e-9, 5.0)
    heights = np.stack([lowest(a, sign) for a in grid])                 # (angles, T)
    ok = heights >= floor
    need = np.where(ok.any(axis=0), grid[np.argmax(ok, axis=0)], max_deg)
    width = max(1, int(0.3 * clip.fps))
    padded = np.pad(need, width, mode="edge")
    need = np.array([padded[k:k + 2 * width + 1].max() for k in range(clip.frames)])           # hold the peak
    need = np.convolve(np.pad(need, width, mode="edge"), np.ones(2 * width + 1) / (2 * width + 1), mode="valid")
    builder = Builder(spec, clip.frames, clip.fps)
    builder.load(clip)
    for joint in tail:
        builder.rotate(joint, "pitch", sign * need)
    out = builder.clip(clip.name)
    out.source, out.licence = clip.source, clip.licence
    return out


def ground(spec: ArticulationSpec, clip: MotionClip, family: str, *, airborne: bool = False) -> MotionClip:
    """Put the soles on the ground: their lowest point in the clip at z = 0, unless the clip flies. A body with no
    legs (a serpent) rests on its lowest joint."""
    if airborne:
        return clip
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    feet = soles_of(spec, family) or [j.joint_id for j in spec.joints]
    z = clip_world(spec, clip)[:, [index[f] for f in feet], 2, 3]
    shift = float(z.min())                                      # no sole below the ground in any frame
    root = clip.root_translation.copy()
    root[:, 2] -= shift
    return MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations, root_translation=root,
                      name=clip.name, source=clip.source, licence=clip.licence)


def to_rig(reference: dict, clip: MotionClip, target: ArticulationSpec, family: str, *, plant: bool = True,
           airborne: bool = False) -> tuple[MotionClip, dict]:
    """``clip`` of the reference rig moved onto ``target`` by roles, grounded and, for ground actions, with planted
    feet (``ik.plant_contacts``). Returns the clip and the retargeter's report."""
    from .rigs import body_scale

    mapping = role_mapping(reference["rig"], target)
    length_scaled = family in LENGTH_FAMILIES
    moved, report = retarget(clip, reference["spec"], target, mapping=mapping, scale_root=not length_scaled,
                             reversed_chains=True, relative=(reference["rig"], family) in RELATIVE_RIGS)
    if length_scaled:
        # A snake or a spider is sized by its length: its path scales by the ratio of body lengths, not hip heights.
        ratio = body_scale(target) / max(body_scale(reference["spec"]), 1e-9)
        moved = MotionClip(fps=moved.fps, joint_ids=moved.joint_ids, rotations=moved.rotations,
                           root_translation=moved.root_translation * ratio, name=moved.name)
        report["root_scale"] = ratio
    moved.licence, moved.source = clip.licence, clip.source
    moved = ground(target, moved, family, airborne=airborne)
    if not airborne:
        moved = lift_tail(target, moved)
        moved.licence, moved.source = clip.licence, clip.source
    if plant and not airborne:
        feet = feet_of(target, family)
        if feet:
            contacts = detect_contacts(target, moved, feet)
            planted = plant_contacts(moved, target, feet, contacts)
            # A dragged foot (a zombie's) slides while it reads as a contact: pinned, it stays behind until the leg is
            # straight (reviewer, 10 December: 0.49 h behind the pelvis, 0.18 h in the source). Its slide is the style.
            # People only: a kaiju's long legs move their planted feet that far as a matter of course (its foot slide
            # doubled without planting).
            grown = foot_reach(target, planted, feet) - foot_reach(target, moved, feet)
            report["plant_reach_growth_h"] = round(grown, 3)
            if family not in PLANT_REACH_FAMILIES or grown <= PLANT_REACH_GROWTH_H:
                moved = planted
            moved.licence, moved.source = clip.licence, clip.source
    return moved, report


PLANT_REACH_GROWTH_H = 0.1     # planting may move a foot this much further from the root (body heights), no more
PLANT_REACH_FAMILIES = ("humanoid",)      # where that limit holds (measured on people)


def foot_reach(spec: ArticulationSpec, clip: MotionClip, feet: list[str]) -> float:
    """The furthest any foot gets from the root over the clip, across the ground, in body heights."""
    from ...articulation.motion import joint_positions
    from .rigs import body_scale

    index = {j.joint_id: n for n, j in enumerate(spec.joints)}
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    P = joint_positions(clip_world(spec, clip))
    reach = np.linalg.norm(P[:, [index[f] for f in feet], :2] - P[:, root:root + 1, :2], axis=-1)
    return float(reach.max() / max(body_scale(spec), 1e-9))


def rest_height(spec: ArticulationSpec) -> float:
    rest = rest_world(spec)
    return float(np.ptp(rest[:, 2, 3]))
