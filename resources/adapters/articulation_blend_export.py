"""Export a rigged .blend to plain arrays for the articulation kernel (plan §4).

Run: blender --background SOURCE.blend --python articulation_blend_export.py -- --out NEW.npz
     [--mesh OBJECT] [--armature OBJECT] [--actions NAME,NAME] [--max-frames 400] [--all-skinned]
 or: blender --background --factory-startup --python articulation_blend_export.py -- --import RIGGED.glb --out NEW.npz
     (GLB, glTF or FBX from a rigging provider such as AniGen, UniRig or a game asset)

Writes one NPZ with the base mesh in world space (vertices, triangles), dense vertex-group
weights for deforming bones, the armature's rest bones (names, parents, head and tail, rest
matrices) and, per action, every frame's pose-bone world matrices. A JSON sidecar records the
source hash and what was exported. Nothing in the source file is changed.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mesh")
    parser.add_argument("--armature")
    parser.add_argument("--actions", default="")
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--import", dest="import_path", type=Path, help="import a rigged GLB/glTF/FBX first")
    parser.add_argument("--all-skinned", action="store_true",
                        help="every mesh skinned to the armature, merged (a character's body, teeth, eyes and hair)")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def _pick(kind, name):
    if name:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != kind:
            raise ValueError(f"no {kind} object named {name}")
        return obj
    candidates = [o for o in bpy.data.objects if o.type == kind]
    if kind == "MESH":
        skinned = [o for o in candidates if any(m.type == "ARMATURE" for m in o.modifiers)]
        candidates = skinned or candidates
        candidates.sort(key=lambda o: -len(o.data.vertices))
    if not candidates:
        raise ValueError(f"no {kind} object in the file")
    return candidates[0]


def main():
    args = _args()
    if args.out.exists():
        raise ValueError("output already exists")
    if args.import_path is not None:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        suffix = args.import_path.suffix.lower()
        if suffix in {".glb", ".gltf"}:
            bpy.ops.import_scene.gltf(filepath=str(args.import_path))
        elif suffix == ".fbx":
            bpy.ops.import_scene.fbx(filepath=str(args.import_path))
        else:
            raise ValueError(f"cannot import {suffix}")
    mesh_obj = _pick("MESH", args.mesh)
    arm = _pick("ARMATURE", args.armature)
    meshes = [mesh_obj]
    if args.all_skinned:
        meshes = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)] or meshes
    parts_v, parts_f, offsets = [], [], [0]
    for obj in meshes:
        mesh = obj.data
        matrix = np.array(obj.matrix_world)
        co = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        parts_v.append(co @ matrix[:3, :3].T + matrix[:3, 3])
        mesh.calc_loop_triangles()
        tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
        parts_f.append(tris.reshape(-1, 3) + offsets[-1])
        offsets.append(offsets[-1] + len(mesh.vertices))
    vertices = np.concatenate(parts_v)
    faces = np.concatenate(parts_f)
    count = len(vertices)

    bones = list(arm.data.bones)
    names = [b.name for b in bones]
    parents = [names.index(b.parent.name) if b.parent else -1 for b in bones]
    arm_world = np.array(arm.matrix_world)
    heads = np.array([arm_world[:3, :3] @ np.array(b.head_local) + arm_world[:3, 3] for b in bones])
    tails = np.array([arm_world[:3, :3] @ np.array(b.tail_local) + arm_world[:3, 3] for b in bones])
    rest = np.array([arm_world @ np.array(b.matrix_local) for b in bones])
    deform = np.array([b.use_deform for b in bones])

    weights = np.zeros((count, len(names)), dtype=np.float32)
    for obj, offset in zip(meshes, offsets):
        lookup = {gi: names.index(g.name) for gi, g in enumerate(obj.vertex_groups) if g.name in names}
        for v in obj.data.vertices:
            for g in v.groups:
                column = lookup.get(g.group)
                if column is not None and g.weight > 0:
                    weights[offset + v.index, column] = g.weight

    selected = [a.strip() for a in args.actions.split(",") if a.strip()]
    actions = [a for a in bpy.data.actions if not selected or a.name in selected]
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    arrays = {"vertices": vertices, "faces": faces, "bone_names": np.array(names), "bone_parents": np.array(parents),
              "bone_heads": heads, "bone_tails": tails, "bone_rest": rest, "bone_deform": deform, "weights": weights,
              "fps": np.array(fps)}
    exported = []
    if arm.animation_data is None:
        arm.animation_data_create()
    for action in actions:
        start, end = (int(round(x)) for x in action.frame_range)
        frames = list(range(start, min(end, start + args.max_frames - 1) + 1))
        arm.animation_data.action = action
        # Blender 4.4+ (slotted actions): an action made in another file is not bound to this armature until one of its
        # slots is chosen; without one it plays nothing and every frame is the rest pose.
        slots = list(getattr(action, "slots", []) or [])
        if slots and getattr(arm.animation_data, "action_slot", None) is None:
            arm.animation_data.action_slot = next((s for s in slots if getattr(s, "target_id_type", "") == "OBJECT"), slots[0])
        poses = np.empty((len(frames), len(names), 4, 4))
        for k, frame in enumerate(frames):
            scene.frame_set(frame)
            world = np.array(arm.matrix_world)
            for j, name in enumerate(names):
                poses[k, j] = world @ np.array(arm.pose.bones[name].matrix)
        key = f"action_{len(exported)}"
        arrays[key] = poses
        exported.append({"key": key, "name": action.name, "frames": len(frames), "start": start, "end": end})
    np.savez_compressed(args.out, **arrays)
    source = args.import_path if args.import_path is not None else Path(bpy.data.filepath)
    sidecar = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "mesh": mesh_obj.name, "meshes": [o.name for o in meshes], "armature": arm.name, "vertices": count,
               "triangles": int(len(faces)),
               "bones": len(names), "fps": fps, "actions": exported,
               "output_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}
    args.out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in sidecar.items() if k != "actions"}))


if __name__ == "__main__":
    main()
