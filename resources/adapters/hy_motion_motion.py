"""HY-Motion 1.0 (humanoid text-to-motion) as a Forge motion provider: its SMPL-H output to our rigs.

    python hy_motion_motion.py convert --npz SAMPLE_000.npz --body-model BODY_DIR --target SPEC.json --out CLIP.npz
    python hy_motion_motion.py generate --hy-motion REPO --model-path ckpts/tencent/HY-Motion-1.0 \
        --prompt "A person walks forward." --out-dir OUT     # GPU, ~26 GB VRAM; runs HY-Motion's local_infer.py

HY-Motion writes SMPL-H motion as an NPZ per sample: ``poses`` (T, 52*3 or T, 52, 3) local axis-angle
rotations from the SMPL rest pose, optional ``Rh`` (T, 3) global orientation and ``trans`` (T, 3), in
SMPL's frame (Y up, facing +Z). The body model directory (``j_template.bin``, ``kintree.bin``,
``joint_names.json``) ships with HY-Motion's weights. Conversion builds an ``ArticulationSpec`` of the
SMPL-H skeleton with world-aligned binds in Forge axes (Z up, front -Y), turns the rotations into
deltas, then retargets onto the target humanoid by semantic names (``articulation.retarget``).

Licence: Tencent HY-Motion 1.0 Community Licence. It does not apply in the EU, UK or South Korea, and
services above 1M monthly users need a separate licence. Clips carry that in ``licence``; lineage and
the export policy treat it as territory-restricted.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

CANONICAL_TO_FORGE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
LICENCE = "Tencent-HY-Motion-1.0-Community (territory-restricted: not EU, UK, South Korea; >1M MAU needs a licence)"

SMPLH_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2", "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot",
    "Neck", "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
    "L_Index1", "L_Index2", "L_Index3", "L_Middle1", "L_Middle2", "L_Middle3", "L_Pinky1", "L_Pinky2", "L_Pinky3",
    "L_Ring1", "L_Ring2", "L_Ring3", "L_Thumb1", "L_Thumb2", "L_Thumb3", "R_Index1", "R_Index2", "R_Index3",
    "R_Middle1", "R_Middle2", "R_Middle3", "R_Pinky1", "R_Pinky2", "R_Pinky3", "R_Ring1", "R_Ring2", "R_Ring3",
    "R_Thumb1", "R_Thumb2", "R_Thumb3",
]
SMPLH_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
                 20, 22, 23, 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35,
                 21, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50]
SEMANTIC = {
    "Pelvis": "pelvis", "Spine1": "spine_01", "Spine2": "spine_02", "Spine3": "chest", "Neck": "neck", "Head": "head",
    "Hip": "thigh", "Knee": "calf", "Ankle": "foot", "Foot": "toe", "Collar": "clavicle", "Shoulder": "upper_arm",
    "Elbow": "lower_arm", "Wrist": "hand",
}


def _semantic(name: str) -> str | None:
    if name in SEMANTIC:
        return SEMANTIC[name]
    side, _, rest = name.partition("_")
    if side not in {"L", "R"}:
        return None
    suffix = "_l" if side == "L" else "_r"
    if rest in SEMANTIC:
        return SEMANTIC[rest] + suffix
    for finger in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
        if rest.startswith(finger):
            return f"{finger.lower()}_{int(rest[len(finger):]):02d}{suffix}"
    return None


def load_body_model(body_dir: Path) -> tuple[np.ndarray, list[int], list[str]]:
    joints = np.frombuffer((body_dir / "j_template.bin").read_bytes(), dtype=np.float32).reshape(-1, 3).astype(np.float64)
    parents = np.frombuffer((body_dir / "kintree.bin").read_bytes(), dtype=np.int32).astype(int).tolist()
    names_path = body_dir / "joint_names.json"
    names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.exists() else SMPLH_NAMES[:len(joints)]
    return joints, parents, [str(n) for n in names]


def smplh_spec(joints: np.ndarray, parents: list[int], names: list[str]):
    """ArticulationSpec of the SMPL-H skeleton: world-aligned binds, Forge axes, vocabulary semantics."""
    from text2model_forge.articulation.contracts import ArticulationSpec, Joint

    forge = joints @ CANONICAL_TO_FORGE.T
    canonical_names = [n if n in SMPLH_NAMES else (SMPLH_NAMES[i] if i < len(SMPLH_NAMES) else n) for i, n in enumerate(names)]
    specs = []
    for i, name in enumerate(canonical_names):
        parent = parents[i] if i > 0 else -1
        translation = forge[i] - (forge[parent] if parent >= 0 else 0.0)
        specs.append(Joint(joint_id=name, parent_id=canonical_names[parent] if parent >= 0 else None, kind="ball",
                           translation=tuple(float(x) for x in translation), rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                           semantic=_semantic(name), description=f"SMPL-H {name}", confidence=1.0))
    return ArticulationSpec(source_sha256="5" * 64, family="humanoid", coordinate_system="right-handed z-up, front -y (from SMPL-H)",
                            joints=specs)


def _axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = aa / np.where(angle > 1e-12, angle, 1.0)
    x, y, z = np.moveaxis(axis, -1, 0)
    zero = np.zeros_like(x)
    k = np.stack([np.stack([zero, -z, y], -1), np.stack([z, zero, -x], -1), np.stack([-y, x, zero], -1)], -2)
    s = np.sin(angle)[..., None]
    c = np.cos(angle)[..., None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def npz_to_clip(data: dict, spec, *, fps: float = 30.0, name: str = "hy-motion"):
    """SMPL-H sample -> MotionClip on ``smplh_spec``. Rotations are about each joint (SMPL convention)."""
    from text2model_forge.articulation.motion import MotionClip, matrix_to_quat

    poses = np.asarray(data["poses"], dtype=np.float64)
    frames = poses.shape[0]
    poses = poses.reshape(frames, -1, 3)
    joints = len(spec.joints)
    if poses.shape[1] < joints:
        poses = np.concatenate([poses, np.zeros((frames, joints - poses.shape[1], 3))], axis=1)
    local = _axis_angle_to_matrix(poses[:, :joints])
    if "Rh" in data:
        local[:, 0] = _axis_angle_to_matrix(np.asarray(data["Rh"], dtype=np.float64).reshape(frames, 3)) @ local[:, 0]
    m = CANONICAL_TO_FORGE
    deltas = m @ local @ m.T                         # world-aligned binds: deltas are conjugated per joint
    trans = np.asarray(data.get("trans", np.zeros((frames, 3))), dtype=np.float64).reshape(frames, 3) @ m.T
    return MotionClip(fps=fps, joint_ids=[j.joint_id for j in spec.joints], rotations=matrix_to_quat(deltas),
                      root_translation=trans, name=name, source="hy-motion-1.0", licence=LICENCE)


def convert(npz: Path, body_dir: Path, target: Path | None, out: Path) -> dict:
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.articulation.retarget import retarget

    with np.load(npz, allow_pickle=False) as data:
        sample = {k: data[k] for k in data.files}
    joints, parents, names = load_body_model(body_dir)
    source = smplh_spec(joints, parents, names)
    clip = npz_to_clip(sample, source, name=npz.stem)
    report = {"source_joints": len(source.joints), "frames": clip.frames, "licence": LICENCE}
    if target is not None:
        spec = ArticulationSpec.model_validate_json(target.read_text(encoding="utf-8"))
        clip, mapping = retarget(clip, source, spec)
        report["retarget"] = mapping
    clip.save(out)
    report["clip"] = str(out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def generate(repo: Path, model_path: str, prompts: list[str], out_dir: Path, *, seed: int = 0) -> None:  # noqa: ARG001
    """Run HY-Motion's own inference script (GPU; licence territory applies)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = out_dir / "prompts.txt"
    prompt_file.write_text("\n".join(prompts), encoding="utf-8")
    command = [sys.executable, "local_infer.py", "--model_path", model_path, "--input_text_dir", str(out_dir),
               "--output_dir", str(out_dir), "--num_seeds", "1", "--disable_rewrite", "--disable_duration_est"]
    subprocess.run(command, cwd=str(repo), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="hy_motion_motion")
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("convert")
    c.add_argument("--npz", type=Path, required=True)
    c.add_argument("--body-model", type=Path, required=True)
    c.add_argument("--target", type=Path)
    c.add_argument("--out", type=Path, required=True)
    g = commands.add_parser("generate")
    g.add_argument("--hy-motion", type=Path, required=True)
    g.add_argument("--model-path", required=True)
    g.add_argument("--prompt", action="append", required=True)
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "convert":
        print(json.dumps(convert(args.npz, args.body_model, args.target, args.out), indent=1))
    else:
        generate(args.hy_motion, args.model_path, args.prompt, args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
