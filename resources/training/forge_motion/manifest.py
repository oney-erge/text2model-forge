"""Training caches built from a curated dataset (``docs/data-curation-plan.md``, contract section 5).

``build_cache_from_manifest`` reads a dataset run directory whose ``status.json`` says
``ready_for_training``: ``manifest.jsonl``, ``splits.json``, the window files the rows name and the
paraphrase file. It writes a cache that ``data.WindowDataset`` reads with the dataset's own splits,
never a random one. Curation never builds caches; this is the training side of the hand-over.

Four things happen here that curation does not do:

* **ASF joint placement.** The D1 v1 CMU windows were read with each joint at its segment's end, so
  every rotation turned the next segment (thighs locked, upper arms in the T-pose). Such windows are
  converted exactly (``fix_asf_placement``) and re-grounded; the reader is fixed for new data.

* **Root convention.** Sources disagree on where the rest root sits (CMU rests at the origin with the
  standing height in ``root_translation``; ACCAD rests at hip height). Every window is re-expressed
  so the rest root sits at x = y = 0 with the rest skeleton's lowest joint at z = 0, and
  ``root_translation`` is the displacement from that rest. World joint positions are unchanged.
* **Forge rigs.** The evaluation rigs (the warrior, Forge-fitted humanoids) are A-posed Forge
  skeletons facing -Y; mocap skeletons are T-posed or splayed, with other topologies. Each window
  is also retargeted onto ``retarget_per_window`` Forge humanoid fixture rigs (``fixture_rigs``),
  re-grounded and quality-gated, in the same group and split as its parent.
* **Joint text.** Joint names are embedded from the skeleton vocabulary's description of the
  joint's semantic name (``joint_text``), the same text ``sample`` and the exam use, so a CMU
  ``lfemur`` and the warrior's ``hip_l`` both read "left hip and thigh".
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import MotionClip, clip_world, quat_multiply, rest_world, standing_height
from text2model_forge.articulation.retarget import retarget
from text2model_forge.articulation.skeletons import fit_template, template, vocabulary
from text2model_forge.articulation.synthetic import LANDMARKS
from text2model_forge.learn.mocap_formats import ASF_SEMANTICS
from text2model_forge.learn.sources import SOURCES, weights_licence

from .features import CHANNELS, clip_features, graph_distances, skeleton_features
from .spine import hips_level, untwisted

EXCLUDED_SOURCES = {"mixamo", "truebones", "truebones-zoo"}
ALLOWED_BUCKETS = {"commercial", "research"}
FIXTURE_SEED = 41
FIXTURE_COUNT = 24
EXAM_FIXTURES = ("forge-l1-00", "forge-l1-01")          # never used as retarget targets
FOOT_SEMANTICS = ("foot_l", "foot_r")


def data_root() -> Path:
    """Machine data root for datasets, runs and benchmark assets (``FORGE_TRAIN_ROOT``)."""
    return Path(os.environ.get("FORGE_TRAIN_ROOT", Path.home() / "t2mf-native"))


@functools.lru_cache(maxsize=1)
def _vocabulary() -> dict[str, str]:
    return vocabulary()


def joint_text(joint: Joint) -> str:
    """The text embedded for a joint: its vocabulary description, else its own description or name."""
    vocab = _vocabulary()
    if joint.semantic and joint.semantic in vocab:
        return vocab[joint.semantic]
    if joint.description:
        return joint.description.split(" (")[0]
    return re.sub(r"[_\-.:]+", " ", joint.joint_id).strip().lower() or joint.joint_id


def _root(spec: ArticulationSpec) -> int:
    return next(i for i, j in enumerate(spec.joints) if j.parent_id is None)


def asf_end_placed(spec: ArticulationSpec) -> bool:
    """True for ASF rigs read with each joint at its segment's END (the D1 v1 CMU windows).

    That reader gives joint X segment X's rotation but places it where segment X ends, so every
    rotation turns the next segment instead of its own: thighs stay locked to the pelvis and upper
    arms stay in the T-pose while the forearms hang.
    """
    ids = {j.joint_id for j in spec.joints}
    if not {"lhipjoint", "lfemur", "ltibia"} <= ids:
        return False
    children_of_root = [j for j in spec.joints if j.parent_id == "root"]
    return any(np.linalg.norm(j.translation) > 1e-6 for j in children_of_root)


def fix_asf_placement(spec: ArticulationSpec, clip: MotionClip) -> tuple[ArticulationSpec, MotionClip]:
    """Move every ASF joint to the start of its segment and add a tip joint per leaf; rotations unchanged.

    Joint X's translation becomes its parent segment's vector (zero under the root), so segment X's
    rotation turns segment X about its own start, as Acclaim's FK does.
    """
    if not asf_end_placed(spec):
        return spec, clip
    by_id = {j.joint_id: j for j in spec.joints}
    children = spec.children()
    joints = []
    for joint in spec.joints:
        data = joint.model_dump()
        if joint.parent_id is not None:
            parent = by_id[joint.parent_id]
            data["translation"] = (0.0, 0.0, 0.0) if parent.parent_id is None else parent.translation
        if joint.joint_id in ASF_SEMANTICS:
            data["semantic"] = ASF_SEMANTICS[joint.joint_id]
        joints.append(data)
    tips = []
    for joint in spec.joints:
        if joint.parent_id is not None and not children[joint.joint_id]:
            tips.append({"joint_id": f"{joint.joint_id}_end", "parent_id": joint.joint_id, "kind": "fixed",
                         "translation": joint.translation, "rotation_xyzw": (0.0, 0.0, 0.0, 1.0),
                         "side": joint.side, "confidence": joint.confidence})
    data = spec.model_dump()
    data["joints"] = joints + tips
    fixed = ArticulationSpec.model_validate(data)
    identity = np.zeros((clip.frames, len(tips), 4))
    identity[..., 3] = 1.0
    moved = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids) + [t["joint_id"] for t in tips],
                       rotations=np.concatenate([clip.rotations, identity], axis=1),
                       root_translation=clip.root_translation, name=clip.name, source=clip.source, licence=clip.licence)
    return fixed, moved


def reground(spec: ArticulationSpec, clip: MotionClip) -> MotionClip:
    """Shift the clip vertically so the 5th percentile of the lowest foot or toe joint sits at z = 0."""
    world = clip_world(spec, clip)[..., :3, 3]
    feet = [i for i, j in enumerate(spec.joints) if j.semantic in ("foot_l", "foot_r", "toe_l", "toe_r")]
    if not feet:
        return clip
    ground = float(np.percentile(world[:, feet, 2].min(axis=1), 5))
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations,
                      root_translation=clip.root_translation - np.array([0.0, 0.0, ground]),
                      translations=clip.translations, name=clip.name, source=clip.source, licence=clip.licence)


def _rest_yaw(spec: ArticulationSpec) -> float:
    """Yaw that turns the rest skeleton so its left hip lies on +X (so it faces -Y)."""
    rest = rest_world(spec)[:, :3, 3]
    by_semantic = {j.semantic: i for i, j in enumerate(spec.joints) if j.semantic}
    pairs = [("thigh_l", "thigh_r"), ("calf_l", "calf_r"), ("upper_arm_l", "upper_arm_r")]
    lateral = sum((rest[by_semantic[a]] - rest[by_semantic[b]] for a, b in pairs
                   if a in by_semantic and b in by_semantic), np.zeros(3))
    if np.linalg.norm(lateral[:2]) < 1e-9:
        return 0.0
    return -float(np.arctan2(lateral[1], lateral[0]))


def canonical_root(spec: ArticulationSpec, clip: MotionClip) -> tuple[ArticulationSpec, MotionClip]:
    """Express a clip on a canonical rest; world joint positions stay identical.

    The rest is turned about Z so it faces -Y with its left on +X (the motion's own convention),
    then moved so the root sits at (0, 0, height above the rest's lowest joint). With world-aligned
    binds a rest rotation R becomes ``R L R^-1`` on every non-root local rotation and ``L R^-1`` on
    the root; ``root_translation`` absorbs the root's rest move.
    """
    if any(not np.allclose(j.rotation_xyzw, (0.0, 0.0, 0.0, 1.0), atol=1e-6) for j in spec.joints):
        raise ValueError("canonical_root needs world-aligned binds (identity bind rotations)")
    root = _root(spec)
    yaw = _rest_yaw(spec)
    data = spec.model_dump()
    rotations = clip.rotations
    if abs(yaw) > 1e-6:
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        for joint in data["joints"]:
            joint["translation"] = tuple(float(v) for v in turn @ np.asarray(joint["translation"]))
        q = np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])
        q_inv = q * np.array([-1.0, -1.0, -1.0, 1.0])
        order = [spec.joints[i].joint_id for i in range(len(spec.joints))]
        root_column = clip.joint_ids.index(order[root])
        rotations = quat_multiply(quat_multiply(np.broadcast_to(q, rotations.shape), rotations),
                                  np.broadcast_to(q_inv, rotations.shape))
        rotations[:, root_column] = quat_multiply(clip.rotations[:, root_column],
                                                  np.broadcast_to(q_inv, (clip.frames, 4)))
    turned = ArticulationSpec.model_validate(data)
    old_turned = rest_world(turned)[root, :3, 3]
    rest = rest_world(turned)[:, :3, 3]
    new = np.array([0.0, 0.0, old_turned[2] - rest[:, 2].min()])
    data["joints"][root]["translation"] = tuple(float(v) for v in new)
    canonical = ArticulationSpec.model_validate(data)
    old = rest_world(spec)[root, :3, 3]
    moved = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations,
                       root_translation=clip.root_translation + (old - new), translations=clip.translations,
                       name=clip.name, source=clip.source, licence=clip.licence)
    return canonical, moved


# ---------------------------------------------------------------------------------------------
# Forge humanoid fixture rigs (first-party, same convention as the warrior: A-pose, -Y forward)


def _topology(variant: int) -> list:
    """Three Forge humanoid topologies: L1 (20 joints), L1 + toes, and L1 + toes without
    clavicles and middle back (the shape of rigs built from a generated asset, like the warrior)."""
    defs = [d for d in template("humanoid", "L2") if d.name in LANDMARKS or d.name.startswith("toe_")]
    if variant == 0:
        return [d for d in defs if not d.name.startswith("toe_")]
    if variant == 1:
        return defs
    drop = {"clavicle_l", "clavicle_r", "spine_02"}
    parents = {"chest": "spine_01", "upper_arm_l": "chest", "upper_arm_r": "chest"}
    return [dataclasses.replace(d, parent=parents.get(d.name, d.parent)) for d in defs if d.name not in drop]


@functools.lru_cache(maxsize=4)
def fixture_rigs(count: int = FIXTURE_COUNT, seed: int = FIXTURE_SEED) -> tuple[tuple[str, ArticulationSpec], ...]:
    """Deterministic Forge humanoids with varied proportions and three topologies."""
    rng = np.random.default_rng(seed)
    rigs = []
    for n in range(count):
        scales = rng.uniform([.85, .87, .81], [1.16, 1.14, 1.22])
        leg_scale = rng.uniform(.82, 1.18)
        positions = {}
        for name, values in LANDMARKS.items():
            pos = np.array(values, dtype=float) * scales
            if name.startswith(("thigh", "calf", "foot")):
                pos[2] = scales[2] + (pos[2] - scales[2]) * leg_scale
            positions[name] = pos
        for side in ("l", "r"):
            foot = positions[f"foot_{side}"]
            positions[f"toe_{side}"] = np.array([foot[0], foot[1] - 0.13 * scales[1], max(foot[2] - 0.06, 0.01)])
        defs = _topology(n % 3)
        names = {d.name for d in defs}
        landmarks = {k: v for k, v in positions.items() if k in names}
        digest = hashlib.sha256(np.stack([landmarks[k] for k in sorted(landmarks)]).tobytes()).hexdigest()
        spec, _ = fit_template(defs, landmarks, source_sha256=digest, family="humanoid", level="L1")
        rigs.append((f"forge-l1-{n:02d}", spec))
    return tuple(rigs)


# ---------------------------------------------------------------------------------------------
# Retargeting with grounding and a quality gate


def _ankles(spec: ArticulationSpec) -> list[int]:
    by_semantic = {j.semantic: i for i, j in enumerate(spec.joints) if j.semantic}
    return [by_semantic[s] for s in FOOT_SEMANTICS if s in by_semantic]


def _motion_summary(spec: ArticulationSpec, clip: MotionClip) -> dict:
    """Root travel and ankle measurements in body heights (ankles, because every rig has them)."""
    world = clip_world(spec, clip)[..., :3, 3]
    height = standing_height(spec)
    root = world[:, _root(spec)] / height
    ankles = world[:, _ankles(spec)] / height
    lowest = ankles[..., 2].min(axis=1)
    near = ankles[..., 2] - np.percentile(lowest, 5) < 0.03
    speed = np.linalg.norm(np.diff(ankles[..., :2], axis=0), axis=-1) * clip.fps
    slide = speed[near[1:] & near[:-1]]
    return {"travel": (root[-1, :2] - root[0, :2]).tolist(), "ground": float(np.percentile(lowest, 5)),
            "ankle_min": ankles[..., 2].min(axis=0).tolist(), "lift": np.ptp(ankles[..., 2], axis=0).tolist(),
            "slide_p95": float(np.percentile(slide, 95)) if slide.size else 0.0}


def leg_height(spec: ArticulationSpec) -> float:
    """The hips' rest height in body heights: how far a step reaches on this body."""
    rest = clip_world(spec, MotionClip.rest(spec))[0, :, :3, 3]
    hips = next((i for i, j in enumerate(spec.joints) if j.semantic == "pelvis"), _root(spec))     # not a marker at the floor
    return float(rest[hips, 2] - rest[_ankles(spec), 2].min()) / standing_height(spec)


def retarget_window(spec: ArticulationSpec, clip: MotionClip, target: ArticulationSpec, *,
                    by_leg: bool = False, gate: bool = True) -> tuple[MotionClip | None, dict]:
    """Retarget, re-ground and gate the result.

    Grounding puts the target's planted ankles at the source's planted-ankle height (in body
    heights). Rejected when the target's travel differs from the source's by more than 25% (with
    ``by_leg``, travel in leg lengths: a big-headed goblin's step covers less of its height, and every
    captured walk was refused on it for that alone, 16 December. The cache keeps body heights), either
    ankle's lowest point differs from the source's by more than 0.03 h (a floating or sunk foot), an
    ankle lifts more than 0.02 h + 35% above the source's lift, or the near-floor ankle speed grows by more
    than 0.25 h/s. Returns ``(None, report)`` on rejection.

    ``by_leg`` is also the hand-over to a person's own body, whose floor need not be at height 0 and whose ankles have their own
    height above it: an accepted clip then stands on the target's floor as the source stood on its own. Until 24 December a
    character centred on its hips played every recording half its height up in the air.

    ``gate`` False: the clip is handed over whatever the reasons, which stay in the report. For a clip that is planted and judged
    on the target afterwards, as a model's clip is: a walk was refused here for feet that slide before the planting had run.
    """
    clip = hips_level(spec, untwisted(spec, clip))
    moved, report = retarget(clip, spec, target)
    height = standing_height(target)
    before = _motion_summary(spec, clip)
    summary = _motion_summary(target, moved)
    shift = (summary["ground"] - before["ground"]) * height
    moved = MotionClip(fps=moved.fps, joint_ids=moved.joint_ids, rotations=moved.rotations,
                       root_translation=moved.root_translation - np.array([0.0, 0.0, shift]),
                       name=moved.name, source=moved.source, licence=moved.licence)
    after = _motion_summary(target, moved)
    source_travel, target_travel = np.linalg.norm(before["travel"]), np.linalg.norm(after["travel"])
    if by_leg:
        target_travel *= leg_height(spec) / max(leg_height(target), 1e-6)
    reasons = []
    if source_travel > 0.2 and not 0.75 <= target_travel / source_travel <= 1.33:
        reasons.append(f"travel {target_travel:.2f} h against {source_travel:.2f} h")
    if source_travel <= 0.2 and target_travel > source_travel + 0.1:
        reasons.append(f"travel {target_travel:.2f} h against {source_travel:.2f} h")
    drift = max(abs(a - b) for a, b in zip(after["ankle_min"], before["ankle_min"]))
    if drift > 0.03:
        reasons.append(f"ankle height off by {drift:.3f} h")
    if after["slide_p95"] > before["slide_p95"] + 0.25:
        reasons.append(f"foot slide {after['slide_p95']:.2f} h/s against {before['slide_p95']:.2f}")
    lift_gain = max(a - (0.02 + 1.35 * b) for a, b in zip(after["lift"], before["lift"]))
    if lift_gain > 0:
        reasons.append(f"ankle lift grows by {lift_gain:.3f} h beyond the source's")
    quality = {"accepted": not reasons, "reasons": reasons, "source": before, "target": after,
               "matched": report["matched"], "target_joints": report["target_joints"]}
    if by_leg and not (reasons and gate):
        rests = [float(clip_world(s, MotionClip.rest(s))[0, _ankles(s), 2, 3].min()) for s in (spec, target)]
        own_floor = np.array([0.0, 0.0, rests[1] - rests[0] / standing_height(spec) * height])
        moved = dataclasses.replace(moved, root_translation=moved.root_translation + own_floor)
    return (None if reasons and gate else moved), quality


# ---------------------------------------------------------------------------------------------
# The cache


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(dataset: Path) -> list[dict]:
    return [json.loads(line) for line in (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def _rights(row: dict) -> dict:
    rights = row.get("rights") or {}
    return {key: rights.get(key, row.get(key)) for key in ("source_id", "bucket", "licence", "terms_url", "attribution")}


def _action(row: dict) -> str:
    if row.get("family") == "humanoid" and row.get("action") == "walk_forward":
        caption = (row.get("text") or {}).get("caption_canonical") or row.get("caption")
        if row.get("compat_action") == "walk_in_place" or caption == "A person walks in place.":
            return "walk_in_place"
    return str(row.get("action") or row.get("class") or row.get("behaviour"))


def check_dataset(dataset: Path, *, actions: list[str] | None = None) -> tuple[list[dict], dict, dict]:
    """Rows the training step may use, with the dataset's splits and paraphrases. Raises on any breach."""
    dataset = Path(dataset)
    status = json.loads((dataset / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "ready_for_training":
        raise ValueError(f"{dataset} is at {status.get('status')!r}, not ready_for_training")
    splits = json.loads((dataset / "splits.json").read_text(encoding="utf-8"))
    rows = []
    for row in _rows(dataset):
        review = row.get("review")
        if isinstance(review, dict):
            review = review.get("status") or review.get("decision")
        if review not in (None, "accepted"):
            continue
        if actions and _action(row) not in actions:
            continue
        rights = _rights(row)
        source = str(rights["source_id"])
        if source in EXCLUDED_SOURCES or "mixamo" in source.lower() or source not in SOURCES:
            raise ValueError(f"row {row['row_id']}: source {source!r} is excluded or unregistered")
        if SOURCES[source].use == "excluded":
            raise ValueError(f"row {row['row_id']}: source {source!r} is registered as excluded")
        if rights["bucket"] not in ALLOWED_BUCKETS or not rights["licence"] or not rights["terms_url"]:
            raise ValueError(f"row {row['row_id']}: rights unresolved ({rights['bucket']!r})")
        if row.get("split") not in ("train", "val", "test"):
            raise ValueError(f"row {row['row_id']}: no split")
        rows.append(row)
    if not rows:
        raise ValueError("no usable rows")
    group_split = {group: split for split in ("train", "val", "test") for group in splits.get(split, [])}
    for row in rows:
        if group_split.get(row["group_id"], row["split"]) != row["split"]:
            raise ValueError(f"row {row['row_id']}: split {row['split']} disagrees with splits.json")
    paraphrases = {}
    for path in sorted(dataset.glob("paraphrases_v*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("approved") is True:
            paraphrases = {k: v for k, v in data.items() if isinstance(v, list)}
    return rows, splits, paraphrases


def _load_window(path: Path) -> tuple[ArticulationSpec, MotionClip]:
    with np.load(path, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
        clip = MotionClip(fps=float(data["fps"]), joint_ids=[str(j) for j in data["joint_ids"]],
                          rotations=data["rotations"].astype(np.float64),
                          root_translation=data["root_translation"].astype(np.float64), name=path.stem,
                          source="dataset", licence="dataset")
    return spec, clip


def screen_failure(action: str, spec: ArticulationSpec, clip: MotionClip) -> str | None:
    """Why a window's own motion fails the exam's check for its label (``exam.passes``), or None.

    The training side may screen accepted rows with the same yardstick its gate uses; screened rows
    are counted in the cache index, never silently dropped. Actions the exam has no rule for pass.
    """
    from .exam import measure, passes

    if action not in ("walk_forward", "walk_in_place", "idle"):
        return None
    m = measure(spec, clip)
    if passes(action, m):
        return None
    if action == "walk_forward":
        checks = [("short", m["forward_h"] < .25), ("turns", m["heading_max_deg"] > 30), ("drifts", m["lateral_h"] > .15),
                  ("no_steps", m.get("alternating_lifts", 0) < 2), ("fast", m["mean_speed_h_s"] > 1.6)]
    elif action == "idle":
        checks = [("moves", m["horizontal_range_h"] > .10), ("steps", m.get("lift_events", 0) > 0),
                  ("feet_off", m.get("both_feet_contact_fraction", 0) < .8)]
    else:
        checks = [("travels", m["horizontal_range_h"] > .12), ("no_steps", m.get("alternating_lifts", 0) < 2),
                  ("low_lift", min(m.get("max_lift_h", [0])) < .03), ("turns", m["heading_max_deg"] > 30)]
    return next((name for name, failed in checks if failed), "fails")


def _style_token(row: dict) -> str | None:
    from .styles import row_style

    return row_style(row)


def _clip_base(row: dict, paraphrases: dict, window: int, *, release: bool) -> dict:
    """A clip's index entry: everything but its file and skeleton."""
    text = row.get("text") or {}
    base = {"row_id": row["row_id"], "split": row["split"], "group_id": row["group_id"], "action": _action(row),
            "caption": text.get("caption_canonical") or row.get("caption_canonical"),
            # A row's own wordings of its caption (the release's verb paraphrases) before the dataset's per-action file.
            "paraphrases": list(text.get("paraphrases") or []) or paraphrases.get(_action(row), []),
            "source_id": _rights(row)["source_id"],
            # Who moves so (data plan 11B D7.4): "An ogre lumbers forward."; the dataset only gives them where
            # the measured movement shows the archetype.
            "persona_captions": list(text.get("persona_captions") or []),
            # Held items and where the motion comes from (11B D7.8): T2 v2's prop tokens and source-style token.
            "props": list(row.get("props") or []), "source_style": row.get("source_style") or "mocap",
            # The row's style token for T2's style input (plan R2; styles.row_style): its 100STYLE style, else a
            # stated style other than neutral, else none.
            "style_token": _style_token(row),
            "derived": (row.get("lineage") or {}).get("derived"),
            "mirrored": bool((row.get("lineage") or {}).get("mirrored")), "frames": window,
            # For T2 v2: the profile's own cycle flag, and the measured loop error it may be decided from. No threshold
            # is applied here; a row with no flag trains as a non-loop.
            "loop": bool(row.get("loop") or (row.get("flags") or {}).get("loop")),
            "loop_error_h": (row.get("measurements") or {}).get("loop_error_h")}
    if release:
        base.update({"holdout": row.get("holdout"), "performance_id": row["performance_id"],
                     "sampling_weight": row.get("sampling_weight")})
    if not base["caption"]:
        raise ValueError(f"row {row['row_id']}: no canonical caption")
    return base


def _release_window(job: tuple[Path, Path, dict]) -> tuple[str, str, str, int, bool]:
    """One release row's features, written to its clip file: (file name, spec JSON, family, joints, ASF placement fixed)."""
    path, out, row = job
    if _sha256(path) != row["file_sha256"]:
        raise ValueError(f"row {row['row_id']}: file hash mismatch")
    spec, clip = _load_window(path)
    fixed = asf_end_placed(spec)
    if fixed:
        spec, clip = fix_asf_placement(spec, clip)
        clip = reground(spec, clip)
    spec, clip = canonical_root(spec, clip)
    features = clip_features(spec, clip)
    if not np.isfinite(features).all():
        raise ValueError(f"row {row['row_id']}: non-finite features on native")
    name = "clip_" + hashlib.sha1(f"{row['dataset']}:{row['row_id']}|native".encode()).hexdigest()[:16] + ".npy"
    np.save(out / name, features.astype(np.float32))
    return name, spec.model_dump_json(), spec.family, len(spec.joints), fixed


def _release_windows(dataset: Path, out: Path, rows: list[dict], log) -> list[tuple]:
    """``_release_window`` over every row, on all cores: one at a time, 45,000 rows took 11 minutes before each run
    (performance pass, 16 December). The results come back in the rows' order, so the cache is the same."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(dataset / row["file"], out, row) for row in rows]
    workers = min(12, max(1, (os.cpu_count() or 2) // 2))
    if len(jobs) < 400 or workers == 1:
        return [_release_window(job) for job in jobs]
    done = []
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(_release_window, jobs, chunksize=32):
            done.append(result)
            if len(done) % 5000 == 0:
                log(f"cache: {len(done)}/{len(jobs)} windows")
    return done


def build_cache_from_manifest(dataset: Path, out: Path, *, actions: list[str] | None = None,
                              retarget_per_window: int = 2, native: bool = True, window: int = 60,
                              screen: bool = False, seed: int = 0, log=print, release: Path | None = None) -> dict:
    """Write ``out/`` (features, skeletons, ``index.json``) from an accepted dataset. CPU only.

    ``screen`` drops rows whose own (native) motion fails the exam's check for their label, and
    records each drop by reason in ``index["screened"]``.
    """
    dataset, out = Path(dataset), Path(out)
    if release is None:
        rows, splits, paraphrases = check_dataset(dataset, actions=actions)
        manifest_sha, splits_sha = _sha256(dataset / "manifest.jsonl"), _sha256(dataset / "splits.json")
    else:
        from .release import check_release

        if not native or retarget_per_window or actions or screen:
            raise ValueError("The release cache uses the reviewed native rows and holdouts")
        receipt = check_release(release, dataset, approved=True, window=window)
        rows, splits, paraphrases = _rows(release), {"version": "release"}, {}
        manifest_sha, splits_sha = receipt["manifest_sha256"], receipt["audit_sha256"]
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    targets = [(key, spec) for key, spec in fixture_rigs() if key not in EXAM_FIXTURES]
    skeletons: dict[str, dict] = {}

    def skeleton_key(spec: ArticulationSpec) -> str:
        key = "skel_" + hashlib.sha1(spec.model_dump_json().encode()).hexdigest()[:16]
        if key not in skeletons:
            np.savez_compressed(out / f"{key}.npz", skeleton=skeleton_features(spec),
                                graph=graph_distances(spec).astype(np.int16),
                                names=np.array([joint_text(j) for j in spec.joints]),
                                spec_json=np.array(spec.model_dump_json()))
            skeletons[key] = {"file": f"{key}.npz", "joints": len(spec.joints), "root": _root(spec)}
        return key

    clips, rejected = [], {"retarget": 0, "frames": 0}
    reasons: dict[str, int] = {}
    screened: dict[str, int] = {}
    asf_fixed = 0
    ready: dict[int, tuple] = {}
    if release is not None:                                    # windows of another length are left out before they are read
        rejected["frames"] = sum(row["window"]["frames"] != window for row in rows)
        rows = [row for row in rows if row["window"]["frames"] == window]
        ready = dict(enumerate(_release_windows(dataset, out, rows, log)))
    for n, row in enumerate(rows):
        if release is not None:
            name, spec_json, family, joints, fixed = ready.pop(n)
            asf_fixed += fixed
            key = "skel_" + hashlib.sha1(spec_json.encode()).hexdigest()[:16]
            if key not in skeletons:
                skeleton_key(ArticulationSpec.model_validate_json(spec_json))
            clips.append({**_clip_base(row, paraphrases, window, release=True), "clip": f"{row['row_id']}|native", "file": name, "rig": "native",
                          "skeleton": key, "family": family, "retarget": None})
            continue
        path = dataset / row["file"]
        if _sha256(path) != row["file_sha256"]:
            raise ValueError(f"row {row['row_id']}: file hash mismatch")
        spec, clip = _load_window(path)
        if clip.frames != window:
            rejected["frames"] += 1
            continue
        if asf_end_placed(spec):
            spec, clip = fix_asf_placement(spec, clip)
            clip = reground(spec, clip)
            asf_fixed += 1
        spec, clip = canonical_root(spec, clip)
        if screen:
            failure = screen_failure(_action(row), spec, clip)
            if failure:
                key = f"{_action(row)}:{failure}"
                screened[key] = screened.get(key, 0) + 1
                continue
        base = _clip_base(row, paraphrases, window, release=release is not None)
        variants = [("native", spec, clip, None)] if native else []
        # The Forge-rig copies are humanoid fixtures: a creature row keeps its own rig (and its other skeletons come
        # from D6 v3's rig augmentation), instead of failing a humanoid retarget every time.
        copies = min(retarget_per_window, len(targets)) if spec.family in ("humanoid", "biped", "") else 0
        for target_index in rng.choice(len(targets), size=copies, replace=False):
            key, target = targets[int(target_index)]
            moved, quality = retarget_window(spec, clip, target)
            if moved is None:
                rejected["retarget"] += 1
                for reason in quality["reasons"]:
                    reasons[reason.split(" ")[0]] = reasons.get(reason.split(" ")[0], 0) + 1
                continue
            variants.append((key, target, moved, quality))
        for rig, variant_spec, variant_clip, quality in variants:
            features = clip_features(variant_spec, variant_clip)
            if not np.isfinite(features).all():
                raise ValueError(f"row {row['row_id']}: non-finite features on {rig}")
            row_key = f"{row['dataset']}:{row['row_id']}" if release is not None else row["row_id"]
            name = "clip_" + hashlib.sha1(f"{row_key}|{rig}".encode()).hexdigest()[:16] + ".npy"
            np.save(out / name, features.astype(np.float32))
            clips.append({**base, "clip": f"{row['row_id']}|{rig}", "file": name, "rig": rig,
                          "skeleton": skeleton_key(variant_spec), "family": variant_spec.family,
                          "retarget": None if quality is None else {"matched": quality["matched"],
                                                                    "target_joints": quality["target_joints"]}})
        if (n + 1) % 100 == 0:
            log(f"cache: {n + 1}/{len(rows)} rows, {len(clips)} clips")
    sources = sorted({c["source_id"] for c in clips})
    licence = weights_licence(sources)
    census: dict[str, dict] = {}
    for clip in clips:
        census.setdefault(clip["split"], {}).setdefault(clip["action"], 0)
        census[clip["split"]][clip["action"]] += 1
    index = {"split_source": "manifest", "dataset": str(dataset.resolve()), "manifest_sha256": manifest_sha,
             "splits_sha256": splits_sha, "splits_version": splits.get("version"), "window": window,
             "clips": clips, "skeletons": skeletons, "channels": CHANNELS, "sources": sources, "licence": licence,
             "joint_text": "vocabulary-v1", "root_convention": "rest-root-over-lowest-joint-v1",
             "retarget_per_window": retarget_per_window, "native": native, "actions": actions,
             "paraphrases_approved": bool(paraphrases), "rejected": rejected, "retarget_reasons": reasons,
             "screen": "exam-v1" if screen else None, "screened": screened,
             "asf_placement_fixed": asf_fixed,
             "census": census}
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    log(f"cache: {len(clips)} clips from {len(rows)} rows on {len(skeletons)} skeletons; rejected {rejected}; "
        f"screened {screened}; ASF placement fixed on {asf_fixed}; licence {licence['use']}")
    return index


def build_cache_from_manifests(datasets: list[Path], out: Path, *, log=print, **options) -> dict:
    """One cache from several accepted datasets (M4: D2.1 and D6 v3's families). Each dataset is cached in its own
    folder under ``out`` by ``build_cache_from_manifest`` (every rights, split and window check applies to each), and
    the indexes are merged; clip and skeleton files keep their folder in their path."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    merged: dict | None = None
    for dataset in datasets:
        dataset = Path(dataset)
        folder = dataset.name if dataset.parent.name not in ("train",) else dataset.name
        if (out / folder).exists() and any(dataset.name == other.name for other in datasets if other != dataset):
            folder = f"{dataset.parent.name}-{dataset.name}"
        index = build_cache_from_manifest(dataset, out / folder, log=log, **options)
        for clip in index["clips"]:
            clip["file"] = f"{folder}/{clip['file']}"
            clip["dataset"] = folder
        skeletons = {key: {**value, "file": f"{folder}/{value['file']}"} for key, value in index["skeletons"].items()}
        if merged is None:
            merged = {**index, "dataset": [str(dataset.resolve())], "manifest_sha256": {folder: index["manifest_sha256"]},
                      "splits_sha256": {folder: index["splits_sha256"]}, "skeletons": skeletons, "sources": index["sources"]}
            continue
        if index["window"] != merged["window"]:
            raise ValueError(f"{dataset}: window {index['window']} against {merged['window']}")
        merged["dataset"].append(str(dataset.resolve()))
        merged["manifest_sha256"][folder] = index["manifest_sha256"]
        merged["splits_sha256"][folder] = index["splits_sha256"]
        merged["clips"] += index["clips"]
        for key, value in skeletons.items():
            merged["skeletons"].setdefault(key, value)
        merged["sources"] = sorted(set(merged["sources"]) | set(index["sources"]))
        for split, actions in index.get("census", {}).items():
            for action, count in actions.items():
                merged["census"].setdefault(split, {}).setdefault(action, 0)
                merged["census"][split][action] += count
    if merged is None:
        raise ValueError("no datasets")
    merged["licence"] = weights_licence(merged["sources"])
    (out / "index.json").write_text(json.dumps(merged, indent=1), encoding="utf-8")
    log(f"cache: {len(merged['clips'])} clips from {len(datasets)} datasets; licence {merged['licence']['use']}")
    return merged
