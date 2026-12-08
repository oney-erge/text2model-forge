"""T1 anatomy records from clean rigged meshes (data plan 11C): Mesh2Motion's rigged variants and creature bases.

Each mesh is exported with every skinned part merged (``articulation_blend_export.py --all-skinned``), its bones are
named by the roles the motion data uses (``synth.reference.ROLE_MAPS``), and the surface is sampled into a record of
``anatomy_data.convert_record``'s format. A record whose joints are not inside the body is rejected (10.3). The four
share-alike variants are never used.

    python -m text2model_forge.learn.rigged_records --mesh2motion <repo> --out <run> --blender <blender.exe>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .anatomy_data import VOCAB_INDEX, convert_record, joint_vocab_index, joints_inside_fraction
from .synth import reference as R

ADAPTER = R.ADAPTER
SHARE_ALIKE = frozenset({"bunny", "jay", "sintel", "sophia"})   # CC BY-SA meshes in Mesh2Motion: never bundled
LICENCE = "CC0-1.0 (Mesh2Motion art assets)"
SAMPLES = 32768
MIN_INSIDE = 0.9
# rig folder -> (role map, family). The variation GLBs under app/static/assets/<folder>/variations share its skeleton.
RIGS = {"human": ("mesh2motion/human", "humanoid"), "fox": ("mesh2motion/fox", "quadruped"),
        "bird": ("mesh2motion/bird", "bird"), "kaiju": ("mesh2motion/kaiju", "kaiju"),
        "shark": ("mesh2motion/shark", "marine"), "dragon": ("mesh2motion/dragon", "dragon"),
        "spider": ("mesh2motion/spider", "arthropod"), "snake": ("mesh2motion/snake", "serpent"),
        "horse": ("mesh2motion/horse", "quadruped"), "iguana": ("mesh2motion/iguana", "quadruped")}


def assets(root: Path) -> list[dict]:
    """Every usable mesh: the variation GLBs, and the rig files of the rigs with no variations."""
    out = []
    for folder, (rig, family) in RIGS.items():
        variants = sorted((root / "app" / "static" / "assets" / folder / "variations").glob("*.glb"))
        for path in variants:
            if path.stem not in SHARE_ALIKE:
                out.append({"uuid": f"m2m-{folder}-{path.stem}", "path": path, "rig": rig, "family": family, "glb": True})
        blend = root / "assets" / "rigs" / f"rig-{folder}.blend"
        if not variants and blend.exists():
            out.append({"uuid": f"m2m-{folder}-base", "path": blend, "rig": rig, "family": family, "glb": False})
    return out


def semantic_names(rig: str, bone_names: list[str]) -> list[str]:
    """Each bone's Forge role where the role map or a chain names one, else its own name."""
    names = {}
    for role, bone in R.ROLE_MAPS.get(rig, {}).items():
        names.setdefault(bone, role)
    for order, chain in R.CHAINS.get(rig, []):
        if len(order) == 1:
            prefix = re.match(r"([a-z]+(?:_[a-z]+)?)_", order[0][0].replace("\\", ""))
            stem = prefix.group(1) if prefix else None
            if stem:
                for k, bone in enumerate(chain, start=1):
                    names.setdefault(bone, f"{stem}_{k:02d}")
    return [names.get(b, b) for b in bone_names]


def vocab_indices(names: list[str]) -> np.ndarray:
    """Vocabulary index per joint: the project's own role names are looked up exactly (``normalize_bone_name`` reads
    other rigs' conventions and collapses ``tail_01``), and anything else goes through it as usual."""
    return np.array([VOCAB_INDEX.get(name) or joint_vocab_index(name) for name in names], dtype=np.int64)


def sample_surface(vertices: np.ndarray, faces: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` area-weighted surface points with their face normals, as (count, 6)."""
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    if area.sum() <= 0:
        raise ValueError("the mesh has no surface")
    chosen = rng.choice(len(faces), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    points = a[chosen] + u[:, None] * (b - a)[chosen] + v[:, None] * (c - a)[chosen]
    normals = cross[chosen] / np.maximum(area[chosen], 1e-12)[:, None]
    return np.concatenate([points, normals], axis=1)


def prune_markers(names: list[str], parents: np.ndarray, weights: np.ndarray) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Drop end bones that are markers rather than joints, from the leaves up: a bone with no children that is named a
    tip or leaf, or that drives no vertex (a mitten's unused finger bones). A dropped bone's weight goes to its parent.

    Without this, a spider's eight leg tips and a hand's fingertips, which sit on the surface by design, make the
    joints-inside check (10.3) refuse correct rigs. Builder choice for the reviewer to confirm.
    Returns the kept bone indices, their parents (reindexed) and their weights."""
    weights = weights.copy()
    parents = np.asarray(parents, dtype=np.int64)
    alive = np.ones(len(names), dtype=bool)
    while True:
        has_child = np.zeros(len(names), dtype=bool)
        for child, parent in enumerate(parents):
            if alive[child] and parent >= 0:
                has_child[parent] = True
        drop = [n for n in range(len(names)) if alive[n] and not has_child[n] and parents[n] >= 0
                and (re.search(r"(?:^|_)(?:tip|leaf)(?:_|$)", names[n].lower()) or weights[:, n].sum() <= 0.0)]
        if not drop:
            break
        for n in drop:
            weights[:, parents[n]] += weights[:, n]
            weights[:, n] = 0.0
            alive[n] = False
    keep = [n for n in range(len(names)) if alive[n]]
    new_index = {n: k for k, n in enumerate(keep)}
    kept_parents = np.array([new_index.get(int(parents[n]), -1) for n in keep], dtype=np.int64)
    return keep, kept_parents, weights[:, keep]


def item_from_export(lean: Path, *, rig: str, uuid: str, seed: int = 1729, samples: int = SAMPLES) -> dict:
    """``convert_record``'s input from a deform-only export."""
    data = np.load(lean, allow_pickle=False)
    vertices = data["vertices"].astype(np.float64)
    faces = data["faces"].astype(np.int64)
    raw = [str(n) for n in data["bone_names"]]
    keep, parents, weights = prune_markers(raw, data["bone_parents"], data["weights"].astype(np.float64))
    row, col = np.nonzero(weights > 0)
    names = semantic_names(rig, raw)
    names = [names[n] for n in keep]
    roots = np.flatnonzero(parents < 0)
    rng = np.random.default_rng([seed, int(hashlib.sha1(uuid.encode()).hexdigest()[:8], 16)])
    return {"vertices": vertices, "faces": faces, "joints": data["bone_heads"].astype(np.float64)[keep], "joint_names": names,
            "bones": np.array([[p, c] for c, p in enumerate(parents) if p >= 0]).reshape(-1, 2),
            "root_index": int(roots[0]) if len(roots) else 0, "skinning_weights_row": row, "skinning_weights_col": col,
            "skinning_weights_value": weights[row, col], "skinning_weights_shape": weights.shape,
            "pc_w_norm": sample_surface(vertices, faces, samples, rng), "uuid": uuid}


def export_asset(asset: dict, workdir: Path, blender: Path) -> Path:
    """The deform-only export of one asset (Blender, with every skinned mesh merged and no actions)."""
    raw, lean = workdir / f"{asset['uuid']}.export.npz", workdir / f"{asset['uuid']}.deform.npz"
    if lean.exists():
        return lean
    workdir.mkdir(parents=True, exist_ok=True)
    tail = ["--python", str(ADAPTER), "--", "--out", str(raw), "--all-skinned", "--actions", "__none__"]
    if asset["glb"]:
        command = [str(blender), "--background", "--factory-startup", *tail, "--import", str(asset["path"])]
    else:
        command = [str(blender), "--background", str(asset["path"]), *tail]
    done = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
    if not raw.exists():
        raise RuntimeError(f"Blender export failed ({done.returncode}): {done.stderr[-600:]}")
    return R.deform_only(raw, lean)


def split_of(uuid: str) -> str:
    bucket = int(hashlib.sha1(f"t1:{uuid}".encode()).hexdigest()[:8], 16) % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def build(root: Path, out: Path, *, blender: Path, log=print) -> dict:
    out = Path(out)
    records = out / "records_c_mesh2motion"
    records.mkdir(parents=True, exist_ok=True)
    manifest, rejections = [], []
    for asset in assets(Path(root)):
        try:
            lean = export_asset(asset, out / "exports_c", blender)
            item = item_from_export(lean, rig=asset["rig"], uuid=asset["uuid"])
            record = convert_record(item)
        except Exception as error:                              # one bad file is a rejection, not a stop
            rejections.append({"uuid": asset["uuid"], "reason": f"{type(error).__name__}: {str(error)[:200]}"})
            log(f"{asset['uuid']}: failed")
            continue
        if record is None:
            rejections.append({"uuid": asset["uuid"], "reason": "outside convert_record's size limits"})
            continue
        inside = joints_inside_fraction(record["points"], record["joints"])
        if inside < MIN_INSIDE:
            rejections.append({"uuid": asset["uuid"], "reason": "joints_outside", "inside": round(inside, 3)})
            log(f"{asset['uuid']}: joints outside ({inside:.2f})")
            continue
        record["joint_vocab"] = vocab_indices(item["joint_names"]).astype(np.int16)
        record["source"] = np.array("mesh2motion")
        record["licence"] = np.array(LICENCE)
        path = records / f"{asset['uuid']}.npz"
        np.savez_compressed(path, **record)
        named = int((record["joint_vocab"] > 0).sum())
        manifest.append({"uuid": asset["uuid"], "family": asset["family"], "split": split_of(asset["uuid"]),
                         "file": path.relative_to(out).as_posix(), "joints": int(len(record["joints"])),
                         "named_joints": named, "inside": round(inside, 3), "licence": LICENCE,
                         "source_file": str(asset["path"].relative_to(root).as_posix()),
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        log(f"{asset['uuid']}: {len(record['joints'])} joints ({named} named), inside {inside:.2f}")
    (out / "manifest_c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest), encoding="utf-8")
    (out / "rejections_c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejections), encoding="utf-8")
    return {"records": len(manifest), "rejected": len(rejections)}


def sheet(out: Path, uuids: list[str], image: Path) -> Path:
    """Front and side views of each record's points with its joints and bones (named joints filled), for QA."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(uuids), 2, figsize=(7, 3.2 * len(uuids)), squeeze=False)
    for k, uuid in enumerate(uuids):
        data = np.load(out / "records_c_mesh2motion" / f"{uuid}.npz", allow_pickle=False)
        points, joints, parents = data["points"][::16], data["joints"], data["parents"]
        named = data["joint_vocab"] > 0
        for col, axis in enumerate((0, 1)):                      # front (x, z) and side (y, z)
            ax = axes[k][col]
            ax.scatter(points[:, axis], points[:, 2], s=1, c="#bbbbbb")
            for j, p in enumerate(parents):
                if p >= 0:
                    ax.plot(joints[[j, p], axis], joints[[j, p], 2], color="#333333", lw=0.8)
            ax.scatter(joints[named, axis], joints[named, 2], s=12, c="#d62728")
            ax.scatter(joints[~named, axis], joints[~named, 2], s=12, facecolors="none", edgecolors="#1f77b4")
            ax.set_aspect("equal")
            ax.set_title(f"{uuid} {'front' if col == 0 else 'side'}", fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(image, dpi=100)
    plt.close(fig)
    return image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m text2model_forge.learn.rigged_records")
    parser.add_argument("--mesh2motion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blender", type=Path, default=R.BLENDER)
    args = parser.parse_args(argv)
    summary = build(args.mesh2motion, args.out, blender=args.blender)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
