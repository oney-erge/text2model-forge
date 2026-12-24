"""The creature motion dataset package (plan W5): the creature rows of the release selection as GLB, BVH and npz, with an
index, the attribution written from the rows and a verify script.

    python -m forge_motion.package_dataset --release <root>/train/releases/t2-any-relabel --root <root> --out <new folder>

A row goes in only when its own licence lets the file be shared; every other row is counted in ``excluded.json`` with its
reason. Nothing is uploaded."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from string import Template

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, rest_world
from text2model_forge.learn.sources import SOURCES

from .portable import skeleton_glb

SHAREABLE = re.compile(r"(CC0|CC BY(?![ -]?(NC|ND|SA))|Apache-2\.0)")
RESTRICTED = re.compile(r"non-?commercial|no-?deriv|share-?alike|\b(NC|ND|SA)\b", re.I)
# A path of the machine that built the package, never to be published.
PRIVATE = re.compile(r"[A-Za-z]:[\\/]+Users|/home/[a-z]|AppData|t2mf-native", re.I)
TO_YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])        # Forge (z up, faces -y) -> y up, faces +z


def refusal(row: dict) -> str:
    """Why this row's file must not be shared, or "" when it may be."""
    if row.get("family") == "humanoid":
        return "a person, not a creature"
    if (row.get("window") or {}).get("frames") != 120:
        return "not a 4 s window"
    rights = row.get("rights") or {}
    licence = rights.get("licence") or ""
    if rights.get("bucket") != "commercial" or not SHAREABLE.match(licence) or RESTRICTED.search(licence):
        return "licence does not allow sharing"
    source = SOURCES.get(rights.get("source_id"))
    if source is None or source.use != "commercial":
        return "source is not registered for commercial use"
    if licence.startswith("CC BY") and not rights.get("attribution"):
        return "CC BY without attribution"
    return ""


def _zxy_degrees(matrices: np.ndarray) -> np.ndarray:
    """(..., 3) Euler angles of rotation matrices for the channel order Z, X, Y (degrees)."""
    b = np.arcsin(np.clip(matrices[..., 2, 1], -1.0, 1.0))
    locked = np.abs(matrices[..., 2, 1]) > 1.0 - 1e-7
    a = np.where(locked, np.arctan2(matrices[..., 1, 0], matrices[..., 0, 0]), np.arctan2(-matrices[..., 0, 1], matrices[..., 1, 1]))
    c = np.where(locked, 0.0, np.arctan2(-matrices[..., 2, 0], matrices[..., 2, 2]))
    return np.degrees(np.stack([a, b, c], -1))


def write_bvh(spec: ArticulationSpec, clip: MotionClip, path: Path, *, scale: float = 100.0) -> None:
    """A BVH file in centimetres, y up, with every rest rotation zero: offsets are the rest bones as they lie."""
    if clip.translations is not None and np.abs(clip.translations).max() > 1e-6:
        raise ValueError("a joint translates: BVH keeps bone lengths")
    joints = spec.joints
    index = {joint.joint_id: i for i, joint in enumerate(joints)}
    rest = rest_world(spec)
    world = clip_world(spec, clip)
    turned = world[..., :3, :3] @ np.swapaxes(rest[None, :, :3, :3], -1, -2)       # each joint's world rotation since rest
    turned = TO_YUP @ turned @ TO_YUP.T
    places = rest[:, :3, 3] @ TO_YUP.T
    root = next(i for i, joint in enumerate(joints) if joint.parent_id is None)
    travel = world[:, root, :3, 3] @ TO_YUP.T
    names, taken = [], set()
    for joint in joints:
        name = re.sub(r"\s+", "_", joint.joint_id)
        while name in taken:
            name += "_"
        taken.add(name)
        names.append(name)
    children = defaultdict(list)
    for i, joint in enumerate(joints):
        if joint.parent_id is not None:
            children[index[joint.parent_id]].append(i)
    lines, order = ["HIERARCHY"], []

    def visit(i: int, depth: int) -> None:
        pad = "  " * depth
        order.append(i)
        offset = (np.zeros(3) if i == root else places[i] - places[index[joints[i].parent_id]]) * scale
        channels = "6 Xposition Yposition Zposition" if i == root else "3"
        lines.extend([f"{pad}{'ROOT' if i == root else 'JOINT'} {names[i]}", pad + "{",
                      f"{pad}  OFFSET {offset[0]:.5f} {offset[1]:.5f} {offset[2]:.5f}",
                      f"{pad}  CHANNELS {channels} Zrotation Xrotation Yrotation"])
        for child in children[i]:
            visit(child, depth + 1)
        if not children[i]:
            lines.extend([f"{pad}  End Site", pad + "  {", f"{pad}    OFFSET 0.0 0.0 0.0", pad + "  }"])
        lines.append(pad + "}")

    visit(root, 0)
    columns = [travel * scale]
    for i in order:
        parent = joints[i].parent_id
        local = turned[:, i] if parent is None else np.swapaxes(turned[:, index[parent]], -1, -2) @ turned[:, i]
        columns.append(_zxy_degrees(local))
    motion = np.concatenate(columns, axis=1)
    lines.extend(["MOTION", f"Frames: {clip.frames}", f"Frame Time: {1.0 / clip.fps:.8f}"])
    lines.extend(" ".join(f"{v:.5f}" for v in frame) for frame in motion)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_window(path: Path) -> tuple[ArticulationSpec, MotionClip]:
    with np.load(path, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
        clip = MotionClip(fps=float(data["fps"]), joint_ids=[str(j) for j in data["joint_ids"]],
                          rotations=data["rotations"].astype(np.float64),
                          root_translation=data["root_translation"].astype(np.float64),
                          translations=data["translations"].astype(np.float64) if "translations" in data else None)
    return spec, clip


def private_text(path: Path) -> str:
    """The first private path found in a file of the package (npz string arrays and GLB JSON included), or ""."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            text = " ".join(str(data[key]) for key in data.files if data[key].dtype.kind in "US")
    elif path.suffix == ".glb":
        raw = path.read_bytes()
        text = raw[20:20 + int.from_bytes(raw[12:16], "little")].decode("utf-8", "replace")
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    found = PRIVATE.search(text)
    return found.group(0) if found else ""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _export(job: tuple[Path, Path, dict]) -> dict:
    source, out, row = job
    if _sha256(source) != row["file_sha256"]:
        raise ValueError(f"motion file changed for {row['row_id']}")
    spec, clip = load_window(source)
    name = hashlib.sha1(f"{row['dataset']}:{row['row_id']}".encode()).hexdigest()[:16]
    folder = f"{row['family']}/{row['action']}"
    files = {kind: f"{kind}/{folder}/{name}.{kind}" for kind in ("npz", "bvh", "glb")}
    for relative in files.values():
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, out / files["npz"])
    write_bvh(spec, clip, out / files["bvh"])
    skeleton_glb(spec, clip, out / files["glb"])
    for relative in files.values():
        found = private_text(out / relative)
        if found:
            raise ValueError(f"{relative} holds a private path ({found}); nothing was published")
    rights, text = row["rights"], row.get("text") or {}
    return {"id": name, "family": row["family"], "action": row["action"],
            "caption": text.get("caption_canonical") or "", "other_captions": list(text.get("persona_captions") or []),
            "split": row["split"], "source_movement": row["performance_id"], "rig_id": row["rig_id"],
            "licence": rights["licence"], "attribution": rights.get("attribution") or "", "terms_url": rights.get("terms_url") or "",
            "frames": clip.frames, "fps": clip.fps, "joints": len(spec.joints),
            **files, **{f"{kind}_sha256": _sha256(out / relative) for kind, relative in files.items()}}


def _attribution(entries: list[dict]) -> str:
    groups = Counter((e["licence"], e["attribution"] or "(no attribution required)", e["terms_url"]) for e in entries)
    lines = ["# Attribution", "",
             "Written from the rows of this package. Each line names a source, its licence, and how many clips came from it.", ""]
    for (licence, attribution, url), count in sorted(groups.items()):
        said = licence.split(" (")[0] in attribution             # most attributions already name their licence
        lines.append(f"- {attribution.rstrip('.')}{'' if said else f', {licence}'}. {url} ({count} clips)")
    return "\n".join(lines) + "\n"


def _procedural(movement: str) -> bool:
    """A draw of ``synth.trails``: its own performance, but no animator or performer made it."""
    return movement.startswith(("forge-procedural/", "forge-composed/"))


def summarise(entries: list[dict]) -> dict:
    cells = defaultdict(lambda: {"clips": 0, "movements": set()})
    for entry in entries:
        cell = cells[f"{entry['family']}/{entry['action']}"]
        cell["clips"] += 1
        cell["movements"].add(entry["source_movement"])
    movements = {e["source_movement"] for e in entries}
    generated = sum(map(_procedural, movements))
    return {"clips": len(entries), "source_movements": len(movements), "animated_or_captured": len(movements) - generated,
            "procedural_variations": generated,
            "skeletons": len({e["rig_id"] for e in entries}), "families": sorted({e["family"] for e in entries}),
            "actions": sorted({e["action"] for e in entries}), "licences": dict(Counter(e["licence"] for e in entries)),
            "splits": dict(Counter(e["split"] for e in entries)),
            "cells": {key: {"clips": value["clips"], "source_movements": len(value["movements"])} for key, value in sorted(cells.items())}}


def card(entries: list[dict], summary: dict) -> str:
    """The dataset card, every number from the package itself."""
    rows = ["| Body type | Clips | Animated or captured movements | Procedural variations | Actions |", "|---|---:|---:|---:|---:|"]
    for family in summary["families"]:
        mine = [e for e in entries if e["family"] == family]
        movements = {e["source_movement"] for e in mine}
        generated = sum(map(_procedural, movements))
        rows.append(f"| {family} | {len(mine):,} | {len(movements) - generated:,} | {generated:,} | {len({e['action'] for e in mine})} |")
    short: Counter = Counter()
    for name, count in summary["licences"].items():               # the index keeps each row's full wording
        short[re.match(r"CC0( 1\.0)?|CC BY( [0-9.]+)?|Apache-2\.0", name).group(0)] += count
    licences = "\n".join(f"- {name}: {count:,} clips" for name, count in short.most_common())
    cells = summary["cells"].values()
    return Template(Path(__file__).with_name("dataset_card.md").read_text(encoding="utf-8")).substitute(
        clips=f"{summary['clips']:,}", animated=f"{summary['animated_or_captured']:,}", procedural=f"{summary['procedural_variations']:,}",
        skeletons=f"{summary['skeletons']:,}", family_table="\n".join(rows), licence_list=licences,
        single=sum(c["source_movements"] == 1 for c in cells), cells=len(cells))


def contact_sheets(out: Path, entries: list[dict], *, clips: int = 8, moments: int = 6) -> int:
    """One picture per body type and action: up to ``clips`` clips, each of another source movement where there are
    enough, seen from the side at ``moments`` moments (left limbs red, right blue, the floor green)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = defaultdict(dict)
    for entry in sorted(entries, key=lambda e: e["id"]):                           # the hashed id: a fixed, mixed order
        cells[entry["family"], entry["action"]].setdefault(entry["source_movement"], []).append(entry)
    (out / "sheets").mkdir(exist_ok=True)
    for (family, action), movements in sorted(cells.items()):
        picked, groups = [], [list(group) for group in movements.values()]
        while len(picked) < clips and any(groups):
            picked.extend(group.pop(0) for group in groups if group and len(picked) < clips)
        # A snake or a fish seen from the side is a line: those are drawn from above, head up the page.
        above = family in ("serpent", "marine")
        figure, axes = plt.subplots(len(picked), moments, figsize=(1.6 * moments, 1.6 * len(picked)), squeeze=False)
        for row, entry in enumerate(picked):
            spec, clip = load_window(out / entry["npz"])
            world = clip_world(spec, clip)[..., :3, 3]
            index = {joint.joint_id: i for i, joint in enumerate(spec.joints)}
            across, up = (0, 1) if above else (1, 2)
            along = world[:, :, across] - world[:, :, across].mean(axis=1, keepdims=True)
            half = 0.6 * max(float(np.ptp(along)), float(np.ptp(world[:, :, up] - world[:, :, up].mean(axis=1, keepdims=True))), 1e-3)
            for column in range(moments):
                axis, t = axes[row][column], round(column * (clip.frames - 1) / (moments - 1))
                for i, joint in enumerate(spec.joints):
                    if joint.parent_id is None:
                        continue
                    semantic = joint.semantic or joint.joint_id
                    colour = "#c0392b" if semantic.endswith("_l") else "#2471a3" if semantic.endswith("_r") else "#222222"
                    pair = [index[joint.parent_id], i]
                    if above:
                        axis.plot(world[t, pair, 0], world[t, pair, 1], color=colour, linewidth=1.2)
                    else:
                        axis.plot(-world[t, pair, 1], world[t, pair, 2], color=colour, linewidth=1.2)
                if above:                                       # follows the body; it faces -y, so the head is at the bottom
                    cx, cy = float(world[t, :, 0].mean()), float(world[t, :, 1].mean())
                    axis.set(xlim=(cx - half, cx + half), ylim=(cy + half, cy - half), aspect="equal", xticks=[], yticks=[])
                    continue
                middle, floor = -float(world[t, :, 1].mean()), min(0.0, float(world[:, :, 2].min()))
                axis.axhline(0.0, color="#22aa22", linewidth=0.6)
                axis.set(xlim=(middle - half, middle + half), ylim=(floor - 0.05 * half, floor + 1.95 * half), aspect="equal",
                         xticks=[], yticks=[])
            axes[row][0].set_title(entry["caption"][:80], fontsize=7, loc="left")
        figure.subplots_adjust(0.004, 0.004, 0.996, 0.97, 0.03, 0.18)
        figure.savefig(out / "sheets" / f"{family}_{action}.png", dpi=80)
        plt.close(figure)
    return len(cells)


def write_index(out: Path, entries: list[dict]) -> None:
    (out / "index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        print("pyarrow is not installed: index.parquet was not written (pip install pyarrow, then build again)")
        return
    pq.write_table(pa.Table.from_pylist(entries), out / "index.parquet")


def refresh(out: Path, *, sheets: bool = True, log=print) -> dict:
    """Card, attribution and pictures written again from the package's own index; the motion files stay as they are."""
    entries = [json.loads(line) for line in (out / "index.jsonl").read_text(encoding="utf-8").splitlines() if line]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    (out / "ATTRIBUTION.md").write_text(_attribution(entries), encoding="utf-8")
    (out / "README.md").write_text(card(entries, summary), encoding="utf-8")
    if sheets:
        shutil.rmtree(out / "sheets", ignore_errors=True)
        log(f"{contact_sheets(out, entries)} contact sheets")
    for path in [out / "ATTRIBUTION.md", out / "README.md"]:
        found = private_text(path)
        if found:
            raise ValueError(f"{path.name} holds a private path ({found})")
    return summary


def build(release: Path, root: Path, out: Path, *, limit: int | None = None, workers: int = 8, sheets: bool = True,
          log=print) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists; name a new folder")
    rows = [json.loads(line) for line in (release / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
    excluded: Counter = Counter()
    jobs = []
    for row in rows:
        reason = refusal(row)
        if reason:
            excluded[reason] += 1
            continue
        jobs.append((root / row["file"], out, row))                               # the selection names files from the root
    jobs = jobs[:limit]
    out.mkdir(parents=True)
    if workers > 1 and len(jobs) >= 200:
        with ProcessPoolExecutor(workers) as pool:
            entries = list(pool.map(_export, jobs, chunksize=16))
    else:
        entries = [_export(job) for job in jobs]
    write_index(out, entries)
    if sheets:
        log(f"{contact_sheets(out, entries)} contact sheets")
    (out / "ATTRIBUTION.md").write_text(_attribution(entries), encoding="utf-8")
    (out / "excluded.json").write_text(json.dumps(dict(excluded), indent=1), encoding="utf-8")
    summary = {**summarise(entries), "release_manifest_sha256": _sha256(release / "manifest.jsonl")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("dataset_verify.py"), out / "verify.py")
    (out / "README.md").write_text(card(entries, summary), encoding="utf-8")
    for path in [out / "index.jsonl", out / "ATTRIBUTION.md", out / "summary.json", out / "verify.py", out / "README.md"]:
        found = private_text(path)
        if found:
            raise ValueError(f"{path.name} holds a private path ({found})")
    log(json.dumps({k: summary[k] for k in ("clips", "source_movements", "skeletons")} | {"excluded": dict(excluded)}))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--refresh", action="store_true", help="rewrite the card, attribution and pictures of --out")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-sheets", action="store_true")
    args = parser.parse_args()
    if args.refresh:
        refresh(args.out, sheets=not args.no_sheets)
        return
    if args.release is None or args.root is None:
        parser.error("--release and --root are needed to build")
    build(args.release, args.root, args.out, limit=args.limit, workers=args.workers, sheets=not args.no_sheets)


if __name__ == "__main__":
    main()
