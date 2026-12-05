"""UniMate (H1) as a Forge motion provider: our rig in, a MotionClip out (plan §4 H).

Run in the training environment (``envs/motion``) with the UniMate checkout on ``--unimate``:

    python unimate_motion.py asset  --spec SPEC.json --out ASSET_DIR [--name NAME]
    python unimate_motion.py sample --asset ASSET_DIR --exp-dir EXP --prompt "An object flaps its wings." \
        --out CLIP.npz [--device cpu] [--repetitions 1] [--cfg 3]

``asset`` writes a UniMate asset directory (``cond.npy`` + ``summary.json``) from an
``ArticulationSpec`` with world-aligned binds: joints in breadth-first order, Forge axes (Z up,
front -Y) turned into UniMate's canonical frame (Y up, +Z front), grounded and scaled to a
leaf-to-leaf diameter of 2, labelled with UniMate's joint vocabulary, and a facing pair chosen
from geometry (so a rig whose bone names say "left" on the character's right still faces the
right way). The topology features come from UniMate's own ``build_topology_cond``.

``sample`` runs UniMate's sampler and converts each generated motion back to a ``MotionClip`` on
the original spec (rotations are deltas from the identity T-pose, so only the axis change and the
scale are undone), and checks the conversion against UniMate's own FK. Licence: UniMate code MIT,
checkpoints CC-BY-NC-4.0 -> clips are research-only (recorded in the clip and the report).
UniMate handles at most 71 joints with the released checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

CANONICAL_TO_FORGE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
LICENCE = "CC-BY-NC-4.0 (UniMate checkpoint): research only"

VOCABULARY = {
    "pelvis": "Hips", "spine_01": "Spine", "spine_02": "Spine", "chest": "Spine", "neck": "Neck", "head": "Head",
    "jaw": "Jaw", "eye": "Eye", "ear": "Ear", "clavicle": "Shoulder", "upper_arm": "Upper Arm",
    "upper_arm_twist": "Upper Arm Twist", "lower_arm": "Forearm", "lower_arm_twist": "Forearm Twist", "hand": "Hand",
    "thigh": "Thigh", "thigh_twist": "Thigh", "calf": "Shin", "foot": "Foot", "toe": "Toe",
    "thumb": "Thumb Finger", "index": "Index Finger", "middle": "Middle Finger", "ring": "Ring Finger",
    "pinky": "Pinky Finger", "tail": "Tail", "wing": "Wing", "front_shoulder": "Shoulder",
    "front_upper_leg": "Front Leg", "front_lower_leg": "Front Leg", "front_foot": "Front Leg", "front_toe": "Front Toe",
    "back_thigh": "Thigh", "back_calf": "Shin", "back_foot": "Foot", "back_toe": "Toe", "abdomen": "Abdomen",
    "mandible": "Jaw", "antenna": "Antenna", "leg": "Leg", "base": "Root", "hand_end": "Hand End", "foot_end": "Foot End",
    "toe_end": "Toe End", "head_end": "Head End", "tail_end": "Tail End",
}


def _label(semantic: str | None, x: float) -> str:
    """UniMate vocabulary label for a Forge semantic name; side from geometry (+X is the character's left)."""
    if not semantic:
        return "Bone"
    core = semantic
    for suffix in ("_l", "_r"):
        if core.endswith(suffix):
            core = core[:-2]
    sided = core != semantic
    while core and core[-1].isdigit():
        core = core.rstrip("0123456789").rstrip("_")
    base = core
    for key in sorted(VOCABULARY, key=len, reverse=True):
        if base == key or base.startswith(key + "_"):
            word = VOCABULARY[key]
            break
    else:
        word = base.replace("_", " ").title()
    if sided or abs(x) > 1e-6 and word in {"Wing", "Eye", "Ear", "Shoulder", "Upper Arm", "Forearm", "Hand", "Thigh",
                                           "Shin", "Foot", "Toe", "Front Leg", "Front Toe", "Leg"}:
        return f"{'Left' if x > 0 else 'Right'} {word}"
    return word


def build_asset(spec_json: Path, out: Path, name: str, unimate: Path) -> dict:
    sys.path.insert(0, str(unimate))
    from data_process.utils.motion_features import build_topology_cond
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.articulation.motion import rest_world

    spec = ArticulationSpec.model_validate_json(spec_json.read_text(encoding="utf-8"))
    if any(not np.allclose(j.rotation_xyzw, (0, 0, 0, 1), atol=1e-6) for j in spec.joints):
        raise ValueError("UniMate adapter needs world-aligned binds")
    if len(spec.joints) > 71:
        raise ValueError(f"{len(spec.joints)} joints: the released UniMate checkpoint handles at most 71")
    positions = rest_world(spec)[:, :3, 3]
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    children = spec.children()
    root = next(j.joint_id for j in spec.joints if j.parent_id is None)
    order, queue = [], deque([root])
    while queue:
        current = queue.popleft()
        order.append(current)
        queue.extend(children[current])
    old = [index[j] for j in order]
    parents = np.array([-1 if spec.joint(j).parent_id is None else order.index(spec.joint(j).parent_id) for j in order])
    canonical = positions[old] @ CANONICAL_TO_FORGE          # Forge -> canonical (inverse of a rotation)
    leaves = [k for k, j in enumerate(order) if not children[j]]
    pts = canonical[leaves] if len(leaves) >= 2 else canonical
    diameter = float(np.max(np.linalg.norm(pts[:, None] - pts[None], axis=2))) or 1.0
    scale = 2.0 / diameter
    centre = np.array([canonical[0, 0], canonical[:, 1].min(), canonical[0, 2]])
    canonical = (canonical - centre) * scale
    offsets = np.array([canonical[k] - (canonical[parents[k]] if parents[k] >= 0 else 0.0) for k in range(len(order))])
    labels = [_label(spec.joint(j).semantic, positions[index[j], 0]) for j in order]
    identity = np.tile([1.0, 0.0, 0.0, 0.0], (len(order), 1))
    hips = [k for k, j in enumerate(order) if (spec.joint(j).semantic or "").split("_")[0] in {"thigh", "back"} and
            (spec.joint(j).semantic or "").startswith(("thigh", "back_thigh"))]
    if len(hips) < 2:
        hips = [k for k, j in enumerate(order) if (spec.joint(j).semantic or "").startswith(("upper_arm", "clavicle", "wing_shoulder"))]
    face = None
    if len(hips) >= 2:
        pair = sorted(hips[:2], key=lambda k: positions[old[k], 0])  # smaller x = character's right
        face = [int(pair[0]), int(pair[1])]
    cond = build_topology_cond(name, parents.tolist(), offsets, [str(j) for j in order], labels, canonical, identity, identity,
                               face_joint_idxs=face, body_axis=False, scale_factor=scale, ground_height=None)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "cond.npy", {name: cond}, allow_pickle=True)
    (out / "summary.json").write_text(json.dumps({"name": name, "stats_dataset": "objaverse", "source": "text2model-forge",
                                                  "joints": len(order)}, indent=2), encoding="utf-8")
    canon = {"order": order, "scale": scale, "centre": centre.tolist(), "spec": json.loads(spec.model_dump_json()),
             "labels": labels, "face": face, "offsets": offsets.tolist(), "canonical": canonical.tolist()}
    (out / "forge_canonical.json").write_text(json.dumps(canon, indent=1), encoding="utf-8")
    return {"asset": str(out), "joints": len(order), "labels": labels, "face": face, "scale": scale}


def _cpu_exp(exp_dir: Path, device: str) -> Path:
    if device != "cpu":
        return exp_dir
    target = exp_dir.parent / f"{exp_dir.name}-cpu"
    (target / "checkpoints").mkdir(parents=True, exist_ok=True)
    config = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    config["sampling"]["device"] = "cpu"
    (target / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    for extra in exp_dir.glob("*.npy"):
        if not (target / extra.name).exists():
            shutil.copy2(extra, target / extra.name)
    for checkpoint in (exp_dir / "checkpoints").glob("*.pt"):
        link = target / "checkpoints" / checkpoint.name
        if not link.exists():
            try:
                os.link(checkpoint, link)
            except OSError:
                shutil.copy2(checkpoint, link)
    return target


def to_motion_clip(features: np.ndarray, canon: dict, *, unimate: Path, name: str, fps: float = 30.0):
    sys.path.insert(0, str(unimate))
    from unimate.utils.motion_utils import recover_unimate_anim_from_rot, recover_unimate_joint_pos_from_rot
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.articulation.motion import MotionClip, clip_world, matrix_to_quat, quat_to_matrix

    spec = ArticulationSpec.model_validate(canon["spec"])
    order = canon["order"]
    parents = [-1 if spec.joint(j).parent_id is None else order.index(spec.joint(j).parent_id) for j in order]
    offsets = np.asarray(canon["offsets"], dtype=float)
    rest = np.asarray(canon["canonical"], dtype=float)
    anim = recover_unimate_anim_from_rot(features, np.asarray(parents), offsets)
    local = anim.rotations.qs                                                   # (T, J, 4) w-first, canonical frame
    xyzw = np.concatenate([local[..., 1:], local[..., :1]], axis=-1)
    m = CANONICAL_TO_FORGE
    deltas = m @ quat_to_matrix(xyzw) @ m.T
    root_canonical = anim.positions[:, 0]
    root_forge = (root_canonical / canon["scale"] + np.asarray(canon["centre"])) @ m.T
    rest_root = (rest[0] / canon["scale"] + np.asarray(canon["centre"])) @ m.T
    clip = MotionClip(fps=fps, joint_ids=list(order), rotations=matrix_to_quat(deltas), root_translation=root_forge - rest_root,
                      name=name, source="unimate:unimate_uniml3d_f60_v3", licence=LICENCE)
    # Cross-check with UniMate's own FK (in canonical units).
    theirs = recover_unimate_joint_pos_from_rot(features, np.asarray(parents), offsets)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    ours = clip_world(spec, clip)[:, [index[j] for j in order]][..., :3, 3]
    ours_canonical = (ours @ m - np.asarray(canon["centre"])) * canon["scale"]
    error = float(np.abs(ours_canonical - theirs).max())
    return clip, error


def dataset_spec(cond: dict, name: str):
    """ArticulationSpec for a UniMate dataset or example asset (its own cond), in Forge axes."""
    from text2model_forge.learn.records import uniml3d_spec

    return uniml3d_spec(cond, name)


def features_to_dataset_clip(features: np.ndarray, cond: dict, spec, *, unimate: Path, name: str, fps: float = 30.0):
    """UniMate features for a skeleton whose rest rotations are not identity (dataset / example assets).

    Decodes with UniMate's own FK to global transforms, then takes each joint's world rotation since
    the T-pose (``G(t) G_tpose^-1``) and the root's travel, on ``spec``'s world-aligned T-pose bind.
    Returns the clip and the max position error against UniMate's FK (canonical units).
    """
    sys.path.insert(0, str(unimate))
    import Animation as animation_lib
    from unimate.utils.motion_utils import recover_unimate_anim_from_rot
    from text2model_forge.articulation.motion import MotionClip, clip_world, matrix_to_quat, quat_to_matrix

    parents = np.asarray(cond["parents"])
    anim = recover_unimate_anim_from_rot(features, parents, np.asarray(cond["offsets"], dtype=float))
    globals_ = np.asarray(animation_lib.transforms_global(anim))                # (T, J, 4, 4) canonical
    rest_q = np.asarray(cond["tpos_global_rotations"], dtype=float)
    rest_r = quat_to_matrix(np.concatenate([rest_q[:, 1:], rest_q[:, :1]], axis=1))
    world_delta = globals_[..., :3, :3] @ np.swapaxes(rest_r, -1, -2)[None]
    m = CANONICAL_TO_FORGE
    world_delta = m @ world_delta @ m.T
    local = np.empty_like(world_delta)
    for j, parent in enumerate(parents):
        local[:, j] = world_delta[:, j] if parent < 0 else np.swapaxes(world_delta[:, parent], -1, -2) @ world_delta[:, j]
    positions = globals_[..., :3, 3]
    tpos = np.asarray(cond["tpos_first_frame"], dtype=float)
    root = int(np.flatnonzero(parents < 0)[0])
    ids = [j.joint_id for j in sorted(spec.joints, key=lambda j: int(j.joint_id[:3]))]
    clip = MotionClip(fps=fps, joint_ids=ids, rotations=matrix_to_quat(local),
                      root_translation=(positions[:, root] - tpos[root]) @ m.T, name=name,
                      source="unimate:unimate_uniml3d_f60_v3", licence=LICENCE)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    ours = clip_world(spec, clip)[:, [index[i] for i in ids]][..., :3, 3] @ m
    error = float(np.abs(ours - positions).max())
    return clip, error


def sample(asset: Path, exp_dir: Path, prompts: list[str], out: Path, *, unimate: Path, device: str, repetitions: int,
           cfg: float, seed: int) -> dict:
    asset, exp_dir, out, unimate = asset.resolve(), exp_dir.resolve(), out.resolve(), unimate.resolve()
    exp = _cpu_exp(exp_dir, device)
    work = out.parent / f"{out.stem}_unimate"
    command = [sys.executable, "-m", "unimate.inference.sample", "--exp_dir", str(exp), "--asset", str(asset),
               "--prompt", *prompts, "--output_dir", str(work), "--only_save_motion", "--num_repetitions", str(repetitions),
               "--cfg_scale", str(cfg), "--seed", str(seed)]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(unimate), env.get("PYTHONPATH", "")])
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    completed = subprocess.run(command, cwd=str(unimate), env=env, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"UniMate sampling failed:\n{completed.stderr[-3000:]}")
    canon = json.loads((asset / "forge_canonical.json").read_text(encoding="utf-8"))
    results = []
    for k, path in enumerate(sorted((work / "motions").glob("*.npy"))):
        features = np.load(path)
        clip, error = to_motion_clip(features, canon, unimate=unimate, name=path.stem)
        target = out if k == 0 else out.with_name(f"{out.stem}_{k}{out.suffix}")
        clip.save(target)
        results.append({"clip": str(target), "frames": clip.frames, "fk_crosscheck_error": error, "source": path.name})
    report = {"prompts": prompts, "device": device, "licence": LICENCE, "results": results}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="unimate_motion")
    parser.add_argument("--unimate", type=Path, default=Path("C:/Users/oneye/t2mf-native/providers/UniMate"))
    commands = parser.add_subparsers(dest="command", required=True)
    asset = commands.add_parser("asset")
    asset.add_argument("--spec", type=Path, required=True)
    asset.add_argument("--out", type=Path, required=True)
    asset.add_argument("--name", default="forge_asset")
    run = commands.add_parser("sample")
    run.add_argument("--asset", type=Path, required=True)
    run.add_argument("--exp-dir", type=Path, required=True)
    run.add_argument("--prompt", action="append", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--repetitions", type=int, default=1)
    run.add_argument("--cfg", type=float, default=3.0)
    run.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "asset":
        print(json.dumps(build_asset(args.spec, args.out, args.name, args.unimate), indent=1))
    else:
        print(json.dumps(sample(args.asset, args.exp_dir, args.prompt, args.out, unimate=args.unimate, device=args.device,
                                repetitions=args.repetitions, cfg=args.cfg, seed=args.seed), indent=1))


if __name__ == "__main__":
    main()
