"""Run a typed asset through the any-motion pipeline from a JSON config (plan §4, Phase 1).

For each clip: the untyped baseline (the asset's own weights, no physics), the typed result
(Behaviour Sheet binding, sockets, physics), optionally the director, then F3 on all of them,
saved frames, Blender renders and a side-by-side figure. Every number in the report comes from
the evaluated frames; nothing is asserted.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .behaviour import (MATERIALS, ClothBehaviour, RigidHeldBehaviour, RigidMountedBehaviour, RodBehaviour,
                        confirm_part, estimate_mass, region_digest)
from .blend_import import load_export
from .compose import Binding, animate, typed_binding
from .contracts import ArticulationSpec, Part
from .director import Asset, DirectorState, run_director
from .metrics import RIGID_BEHAVIOURS, measure, mesh_edges
from .motion import rest_world
from .roles import classify_rules, compile_program

BEHAVIOUR_TYPES = {"rigid_held": RigidHeldBehaviour, "rigid_mounted": RigidMountedBehaviour, "cloth": ClothBehaviour,
                   "rod": RodBehaviour}


def attachment_band(mask: np.ndarray, faces: np.ndarray, vertices: np.ndarray, distance: float) -> np.ndarray:
    """Part vertices within ``distance`` (along part edges) of where the part meets the rest of the mesh."""
    edges = mesh_edges(faces)
    crossing = edges[mask[edges[:, 0]] != mask[edges[:, 1]]]
    seeds = np.unique(np.where(mask[crossing[:, 0]], crossing[:, 0], crossing[:, 1]))
    inside = edges[mask[edges].all(axis=1)]
    lengths = np.linalg.norm(vertices[inside[:, 0]] - vertices[inside[:, 1]], axis=1)
    import heapq

    neighbours: dict[int, list[tuple[int, float]]] = {}
    for (a, b), length in zip(inside.tolist(), lengths.tolist()):
        neighbours.setdefault(a, []).append((b, length))
        neighbours.setdefault(b, []).append((a, length))
    best = {int(s): 0.0 for s in seeds}
    heap = [(0.0, int(s)) for s in seeds]
    while heap:
        d, node = heapq.heappop(heap)
        if d > best.get(node, np.inf):
            continue
        for other, length in neighbours.get(node, ()):
            candidate = d + length
            if candidate <= distance and candidate < best.get(other, np.inf):
                best[other] = candidate
                heapq.heappush(heap, (candidate, other))
    band = np.zeros(len(mask), dtype=bool)
    band[list(best)] = True
    return band & mask


def _grip(vertices: np.ndarray, mask: np.ndarray, socket: np.ndarray) -> tuple[tuple, tuple]:
    points = vertices[mask]
    grip = points[np.argmin(np.linalg.norm(points - socket, axis=1))]
    centred = points - points.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    if np.dot(points.mean(axis=0) - grip, axis) < 0:
        axis = -axis
    return tuple(float(x) for x in grip), tuple(float(x) for x in axis / np.linalg.norm(axis))


def build_typed_asset(config: dict, base: Path) -> dict:
    """Load the export and masks, type the parts and confirm them against geometry."""
    export = load_export(base / config["export"], family=config.get("family", "humanoid"),
                         forward=tuple(config.get("forward", (0.0, -1.0, 0.0))),
                         semantic_overrides=config.get("semantic_overrides"))
    spec: ArticulationSpec = export["spec"]
    vertices, faces = export["vertices"], export["faces"]
    fit_report = None
    if config.get("centre_joints"):
        from .joint_fit import centre_joints

        spec, fit_report = centre_joints(spec, vertices, faces, resolution=int(config.get("voxel_resolution", 96)))
    masks_file = np.load(base / config["masks"], allow_pickle=False) if config.get("masks") else {}
    world = rest_world(spec)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    joint_positions = {j.joint_id: world[i, :3, 3] for i, j in enumerate(spec.joints)}
    weights = export["weights"]
    choice = config.get("weights", "export")
    if choice == "voxel":
        from .voxel_binding import voxel_weights

        weights, _ = voxel_weights(spec, vertices, faces, resolution=int(config.get("voxel_resolution", 96)))
    elif choice != "export":
        weights = np.load(base / choice).astype(np.float64)
    dominant = np.argmax(weights, axis=1)
    children = spec.children()

    def owned_surface(joint_id: str) -> np.ndarray:
        ids, stack = set(), [joint_id]
        while stack:
            current = stack.pop()
            ids.add(index[current])
            stack.extend(children[current])
        return vertices[np.isin(dominant, list(ids))]

    all_parts = np.zeros(len(vertices), dtype=bool)
    for item in config.get("parts", []):
        all_parts |= np.asarray(masks_file[item["mask"]], dtype=bool)
    body_surface = vertices[~all_parts]
    parts, part_masks, pin_masks, confirmations = [], {}, {}, []
    for item in config.get("parts", []):
        mask = np.asarray(masks_file[item["mask"]], dtype=bool)
        behaviour_data = dict(item["behaviour"])
        kind = behaviour_data["behaviour"]
        if kind == "rigid_held":
            grip, axis = _grip(vertices, mask, joint_positions[behaviour_data["socket_joint_id"]])
            behaviour_data.setdefault("grip_point", grip)
            behaviour_data.setdefault("grip_axis", axis)
        pin_mask = None
        if "pin" in item:
            pin_mask = attachment_band(mask, faces, vertices, float(item["pin"]["distance"]))
            behaviour_data["pin_region_sha256"] = region_digest(pin_mask) if kind == "cloth" else None
            if kind != "cloth":
                behaviour_data.pop("pin_region_sha256")
            pin_masks[item["part_id"]] = pin_mask
        preset = MATERIALS.get(item.get("material", ""))
        if preset is not None and kind in {"rigid_held", "rigid_mounted"} and "mass_kg" not in behaviour_data:
            behaviour_data["mass_kg"] = max(min(estimate_mass(vertices, faces, mask, preset)["mass_kg"], 500.0), 0.01)
        behaviour = BEHAVIOUR_TYPES[kind].model_validate(behaviour_data)
        part_kind = "rigid" if kind in RIGID_BEHAVIOURS else "deformable"
        parts.append(Part(part_id=item["part_id"], kind=part_kind, confidence=float(item.get("confidence", 0.8)),
                          region_sha256=region_digest(mask), behaviour=behaviour, material=item.get("material"),
                          label=item.get("label"), user_words=item.get("user_words"),
                          evidence_ids=list(item.get("evidence_ids", []))))
        part_masks[item["part_id"]] = mask
        socket = getattr(behaviour, "socket_joint_id", None)
        confirmations.append(confirm_part(item["part_id"], behaviour, vertices, faces, mask,
                                          joint_positions=joint_positions, pin_mask=pin_mask,
                                          socket_surface=owned_surface(socket) if socket else None,
                                          attach_surface=body_surface).model_dump())
    spec = ArticulationSpec.model_validate({**spec.model_dump(), "parts": [p.model_dump() for p in parts]})
    return {"spec": spec, "vertices": vertices, "faces": faces, "weights": weights, "clips": export["clips"],
            "part_masks": part_masks, "pin_masks": pin_masks, "confirmations": confirmations, "joint_fit": fit_report,
            "semantics": export["semantics"], "sidecar": export["sidecar"]}


def _labels(spec: ArticulationSpec, count: int, part_masks: dict[str, np.ndarray]) -> np.ndarray:
    labels = np.zeros(count, dtype=np.int64)
    for part in spec.parts:
        mask = part_masks.get(part.part_id)
        if mask is None or part.behaviour is None:
            continue
        kind = part.behaviour.behaviour
        labels[mask] = 1 if kind in RIGID_BEHAVIOURS else 2 if kind in {"cloth", "rod"} else 3
    return labels


def _render(blender: list[str], script: Path, frames_npz: Path, out: Path, select: list[int], views: list[str], size: int) -> list[str]:
    command = [*blender, "--background", "--factory-startup", "--python", str(script), "--",
               "--frames", str(frames_npz), "--out", str(out), "--select", ",".join(map(str, select)),
               "--views", ",".join(views), "--size", str(size)]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if completed.returncode != 0 or not (out / "render.json").exists():
        raise RuntimeError(f"render failed: {completed.stderr[-2000:] or completed.stdout[-2000:]}")
    return json.loads((out / "render.json").read_text(encoding="utf-8"))["files"]


def comparison_figure(rows: list[tuple[str, Path, list[int]]], view: str, out: Path, title: str, size: int = 256) -> None:
    """Rows of rendered frames (label, render dir, frame numbers) side by side."""
    from PIL import Image, ImageDraw

    columns = max(len(frames) for _, _, frames in rows)
    label_height, title_height = 22, 30
    canvas = Image.new("RGB", (columns * size, title_height + len(rows) * (size + label_height)), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(230, 230, 230))
    for r, (label, directory, frames) in enumerate(rows):
        top = title_height + r * (size + label_height)
        draw.text((8, top + 4), label, fill=(230, 230, 230))
        for c, frame in enumerate(frames):
            path = directory / f"frame_{frame:03d}_{view}.png"
            if path.exists():
                image = Image.open(path).convert("RGB").resize((size, size))
                canvas.paste(image, (c * size, top + label_height))
                draw.text((c * size + 4, top + label_height + size - 16), f"f{frame}", fill=(200, 200, 200))
    canvas.save(out)


def run(config: dict, base: Path, out: Path, *, blender: list[str] | None = None, render_script: Path | None = None,
        log=print) -> dict:
    if out.exists():
        raise ValueError(f"output directory must be new: {out}")
    out.mkdir(parents=True)
    started = time.time()
    typed = build_typed_asset(config, base)
    spec = typed["spec"]
    vertices, faces = typed["vertices"], typed["faces"]
    log(f"typed {len(spec.parts)} parts: " + ", ".join(f"{c['part_id']}={c['behaviour']}:{c['status']}" for c in typed["confirmations"]))
    t = time.time()
    binding = typed_binding(spec, vertices, faces, typed["part_masks"], typed["weights"])
    log(f"typed binding {time.time() - t:.1f}s")
    untyped_binding = Binding.from_dense(spec, typed["weights"], [j.joint_id for j in spec.joints])
    labels = _labels(spec, len(vertices), typed["part_masks"])
    report: dict = {"config": config, "confirmations": typed["confirmations"], "semantics": typed["semantics"],
                    "joint_fit": typed.get("joint_fit"),
                    "source": typed["sidecar"].get("source_sha256"), "clips": {}}
    for clip_name in config.get("clips", list(typed["clips"])):
        clip = typed["clips"][clip_name]
        request = config.get("requests", {}).get(clip_name, clip_name)
        compiled = classify_rules(request, spec)
        program, notes = compile_program(compiled, spec)
        program = program.model_copy(update={"duration_seconds": clip.duration_seconds, "loop": program.loop})
        entry: dict = {"request": request, "compiled": compiled.model_dump(mode="json"), "notes": notes}
        variants = {}
        t = time.time()
        plain = animate(spec.model_copy(update={"parts": []}), vertices, faces, untyped_binding, clip, physics=False)
        plain.spec, plain.part_masks, plain.pin_masks = spec, typed["part_masks"], typed["pin_masks"]
        variants["baseline_untyped"] = plain
        variants["typed"] = animate(spec, vertices, faces, binding, clip, part_masks=typed["part_masks"],
                                    pin_masks=typed["pin_masks"])
        log(f"{clip_name}: animated {time.time() - t:.1f}s")
        for name, animated in variants.items():
            entry[name] = measure(animated, program=program).to_json()
        if config.get("director", {}).get("budget", 0) > 0:
            asset = Asset(vertices=vertices, faces=faces, part_masks=typed["part_masks"], pin_masks=typed["pin_masks"],
                          initial_weights=typed["weights"])
            result = run_director(asset, DirectorState(spec=spec, base_clip=clip), program=program,
                                  budget=int(config["director"]["budget"]), log=log)
            entry["director"] = result.to_json()
            variants["typed_director"] = result.best_animation
        frames = clip.frames
        picks = sorted(set(np.linspace(0, frames - 1, int(config.get("render", {}).get("frames", 5))).round().astype(int).tolist()))
        worst = entry["baseline_untyped"]["worst_frames"][:1]
        select = sorted(set(picks) | set(worst))
        entry["render_frames"] = select
        for name, animated in variants.items():
            path = out / f"{clip_name}_{name}.npz"
            np.savez_compressed(path, rest=vertices.astype(np.float32), faces=faces.astype(np.int32),
                                frames=animated.frames[select].astype(np.float32), labels=labels,
                                frame_numbers=np.asarray(select))
            entry.setdefault("frames_files", {})[name] = path.name
        report["clips"][clip_name] = entry
        summary = {n: entry[n]["score"] for n in variants if n in entry}
        if "director" in entry:
            summary["typed_director"] = entry["director"]["best_score"]
        log(f"{clip_name}: scores {summary}; baseline failing {entry['baseline_untyped']['failing']}; "
            f"typed failing {entry['typed']['failing']}")
    report["seconds"] = round(time.time() - started, 1)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    if blender and render_script:
        views = config.get("render", {}).get("views", ["front", "left"])
        size = int(config.get("render", {}).get("size", 384))
        for clip_name, entry in report["clips"].items():
            rows = []
            for name, file in entry["frames_files"].items():
                directory = out / f"render_{clip_name}_{name}"
                count = len(entry["render_frames"])
                _render(blender, render_script, out / file, directory, list(range(count)), views, size)
                rows.append((f"{clip_name} | {name} | score {entry.get(name, {}).get('score', entry.get('director', {}).get('best_score'))}",
                             directory, list(range(count))))
            for view in views:
                comparison_figure(rows, view, out / f"comparison_{clip_name}_{view}.png",
                                  f"{clip_name} ({view}); frames {entry['render_frames']}; blue = rigid props, orange = cloth")
        log(f"rendered to {out}")
    digest = hashlib.sha256((out / "report.json").read_bytes()).hexdigest()
    return {"report": str(out / "report.json"), "sha256": digest, "seconds": report["seconds"]}
