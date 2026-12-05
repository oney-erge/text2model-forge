"""The fused-statue benchmark: exact ground truth for anatomy and joint providers (plan §4, proof set).

Take a professionally rigged and animated asset, fuse it into one statue (``articulation_fuse.py``
in Blender, labels carried over by ``autolabel.transfer_labels``), run a provider on the statue,
then compare its guess with the asset's own truth:

* part IoU and behaviour accuracy per vertex;
* joint position error, matched by semantic name, and coverage;
* skin-weight error on matched joints;
* most important: drive the recovered rig with the asset's **own** clip (rotations copied by
  semantic name) and measure the surface error against the truly animated mesh.

Both rigs must use world-aligned bind frames on the same rest statue (every rig built by this
package does), so a joint's delta rotation means the same on either.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..articulation.compose import Binding
from ..articulation.contracts import ArticulationSpec
from ..articulation.motion import MotionClip, clip_world, lbs, rest_world


@dataclass
class RigGuess:
    spec: ArticulationSpec
    weights: np.ndarray            # (N, J) in spec joint order
    vertex_part: np.ndarray        # (N,) int part ids
    vertex_behaviour: np.ndarray   # (N,) behaviour class index


def part_iou(truth: np.ndarray, guess: np.ndarray, *, min_vertices: int = 20) -> dict:
    """Mean over true parts of the best IoU with any guessed part."""
    scores = {}
    for part in np.unique(truth):
        mask = truth == part
        if mask.sum() < min_vertices:
            continue
        best = 0.0
        for candidate in np.unique(guess[mask]):
            other = guess == candidate
            best = max(best, float((mask & other).sum() / (mask | other).sum()))
        scores[int(part)] = best
    return {"mean": float(np.mean(list(scores.values()))) if scores else 0.0, "parts": scores}


def behaviour_accuracy(truth: np.ndarray, guess: np.ndarray, classes: tuple[str, ...]) -> dict:
    recall = {}
    for index, name in enumerate(classes):
        mask = truth == index
        if mask.any():
            recall[name] = float(np.mean(guess[mask] == index))
    return {"accuracy": float(np.mean(truth == guess)), "recall": recall}


def match_joints(truth: ArticulationSpec, guess: ArticulationSpec) -> dict[str, str]:
    """True joint id -> guessed joint id, by semantic name (falling back to identical ids)."""
    by_semantic = {}
    for joint in guess.joints:
        key = joint.semantic or joint.joint_id
        by_semantic.setdefault(key, joint.joint_id)
    result = {}
    for joint in truth.joints:
        key = joint.semantic or joint.joint_id
        if key in by_semantic:
            result[joint.joint_id] = by_semantic[key]
    return result


def joint_error(truth: ArticulationSpec, guess: ArticulationSpec, height: float) -> dict:
    matched = match_joints(truth, guess)
    true_world = {j.joint_id: p for j, p in zip(truth.joints, rest_world(truth)[:, :3, 3])}
    guess_world = {j.joint_id: p for j, p in zip(guess.joints, rest_world(guess)[:, :3, 3])}
    errors = {t: float(np.linalg.norm(true_world[t] - guess_world[g]) / height) for t, g in matched.items()}
    named = [j for j in truth.joints if j.semantic]
    return {"mean": float(np.mean(list(errors.values()))) if errors else float("nan"),
            "coverage": len([j for j in named if j.joint_id in matched]) / max(len(named), 1), "per_joint": errors}


def weight_error(truth_spec: ArticulationSpec, truth_weights: np.ndarray, guess: RigGuess) -> float:
    """Mean L1 between true and guessed weight rows over matched joints (rows renormalised)."""
    matched = match_joints(truth_spec, guess.spec)
    if not matched:
        return float("nan")
    t_index = [i for i, j in enumerate(truth_spec.joints) if j.joint_id in matched]
    g_lookup = {j.joint_id: i for i, j in enumerate(guess.spec.joints)}
    g_index = [g_lookup[matched[truth_spec.joints[i].joint_id]] for i in t_index]
    a = np.asarray(truth_weights)[:, t_index]
    b = np.asarray(guess.weights)[:, g_index]
    a = a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(b.sum(axis=1, keepdims=True), 1e-12)
    return float(np.mean(np.abs(a - b).sum(axis=1)))


def retarget_by_semantic(clip: MotionClip, truth: ArticulationSpec, guess: ArticulationSpec) -> MotionClip:
    """Copy delta rotations onto the guessed rig by semantic match; unmatched joints stay at bind."""
    matched = match_joints(truth, guess)
    ids = [j.joint_id for j in guess.joints]
    rotations = np.zeros((clip.frames, len(ids), 4))
    rotations[..., 3] = 1.0
    source = {j: k for k, j in enumerate(clip.joint_ids)}
    for t_id, g_id in matched.items():
        if t_id in source:
            rotations[:, ids.index(g_id)] = clip.rotations[:, source[t_id]]
    return MotionClip(fps=clip.fps, joint_ids=ids, rotations=rotations, root_translation=clip.root_translation.copy(),
                      name=clip.name, source=f"{clip.source}+retarget", licence=clip.licence)


def motion_error(truth_spec: ArticulationSpec, truth_weights: np.ndarray, guess: RigGuess, vertices: np.ndarray,
                 clip: MotionClip) -> dict:
    """Surface error when the guessed rig plays the asset's own clip, relative to body height."""
    height = float(np.ptp(vertices, axis=0).max()) or 1.0
    t_binding = Binding.from_dense(truth_spec, truth_weights, [j.joint_id for j in truth_spec.joints])
    g_binding = Binding.from_dense(guess.spec, guess.weights, [j.joint_id for j in guess.spec.joints])
    truth_frames = lbs(vertices, t_binding.index, t_binding.weights, rest_world(truth_spec), clip_world(truth_spec, clip))
    moved = retarget_by_semantic(clip, truth_spec, guess.spec)
    guess_frames = lbs(vertices, g_binding.index, g_binding.weights, rest_world(guess.spec), clip_world(guess.spec, moved))
    error = np.linalg.norm(truth_frames - guess_frames, axis=2) / height
    return {"mean": float(error.mean()), "p95": float(np.percentile(error, 95)), "worst_frame": int(error.mean(axis=1).argmax())}


def score(guess: RigGuess, *, truth_spec: ArticulationSpec, truth_weights: np.ndarray, truth_part: np.ndarray,
          truth_behaviour: np.ndarray, vertices: np.ndarray, clips: list[MotionClip], classes: tuple[str, ...]) -> dict:
    height = float(np.ptp(vertices, axis=0).max()) or 1.0
    result = {"part_iou": part_iou(truth_part, guess.vertex_part)["mean"],
              "behaviour": behaviour_accuracy(truth_behaviour, guess.vertex_behaviour, classes),
              "joints": {k: v for k, v in joint_error(truth_spec, guess.spec, height).items() if k != "per_joint"},
              "weight_l1": weight_error(truth_spec, truth_weights, guess),
              "motion": [motion_error(truth_spec, truth_weights, guess, vertices, clip) | {"clip": clip.name} for clip in clips]}
    result["motion_mean"] = float(np.mean([m["mean"] for m in result["motion"]])) if result["motion"] else float("nan")
    return result
