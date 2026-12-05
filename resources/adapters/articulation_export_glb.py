"""Write an animated, skinned GLB from the articulation kernel's arrays, then reimport and check it.

Run: blender --background [SOURCE.blend] --python articulation_export_glb.py -- --rig RIG.npz --out NEW.glb
     [--mesh OBJECT]

RIG.npz holds ``joint_names`` (J), ``parents`` (J), ``heads`` (J,3) rest heads, ``world`` (T,J,4,4)
per-frame bone world transforms (rest transform = translation to the head), ``weight_index`` /
``weights`` (N,K) over the J joints, ``vertices`` (N,3) and ``faces`` (F,3), ``fps``.

With a source .blend open and ``--mesh`` naming a mesh with the same vertex count, that mesh is
reused so its UVs and materials survive; otherwise the mesh is built from the arrays. The written
GLB is reimported and a few frames are compared with ``world``-skinned positions; the result is in
``NEW.json``. A failed check exits non-zero.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mesh")
    parser.add_argument("--action", default="forge_motion")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def main():
    args = _args()
    if args.out.exists():
        raise ValueError("output already exists")
    data = np.load(args.rig, allow_pickle=False)
    names = [str(n) for n in data["joint_names"]]
    parents = data["parents"].astype(int)
    heads = data["heads"].astype(float)
    world = data["world"].astype(float)
    vertices = data["vertices"].astype(float)
    faces = data["faces"].astype(int)
    index, weights = data["weight_index"].astype(int), data["weights"].astype(float)
    fps = float(data["fps"])

    mesh_obj = bpy.data.objects.get(args.mesh) if args.mesh else None
    if mesh_obj is not None and len(mesh_obj.data.vertices) != len(vertices):
        mesh_obj = None
    for obj in list(bpy.data.objects):
        if obj is not mesh_obj:
            bpy.data.objects.remove(obj, do_unlink=True)
    for old in list(bpy.data.actions):  # a source file's own clips would be exported (and chosen) otherwise
        bpy.data.actions.remove(old)
    if mesh_obj is None:
        mesh = bpy.data.meshes.new("forge_mesh")
        mesh.from_pydata(vertices.tolist(), [], faces.tolist())
        mesh.update()
        mesh_obj = bpy.data.objects.new("forge_mesh", mesh)
        bpy.context.scene.collection.objects.link(mesh_obj)
    else:
        mesh_obj.matrix_world = Matrix.Identity(4)
        mesh_obj.data.vertices.foreach_set("co", vertices.ravel())
        mesh_obj.modifiers.clear()
        mesh_obj.vertex_groups.clear()
        mesh_obj.parent = None
    scene = bpy.context.scene

    armature = bpy.data.armatures.new("forge_rig")
    arm = bpy.data.objects.new("forge_rig", armature)
    scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    children = {i: [c for c, p in enumerate(parents) if p == i] for i in range(len(names))}
    height = float(np.ptp(vertices, axis=0).max()) or 1.0
    bones = []
    for i, name in enumerate(names):
        bone = armature.edit_bones.new(name)
        bone.head = heads[i].tolist()
        if children[i]:
            tail = heads[children[i]].mean(axis=0)
        elif parents[i] >= 0:
            tail = heads[i] + (heads[i] - heads[parents[i]]) * 0.3
        else:
            tail = heads[i] + np.array([0, 0, 0.05 * height])
        if np.linalg.norm(tail - heads[i]) < 1e-4 * height:
            tail = heads[i] + np.array([0, 0, 0.02 * height])
        bone.tail = tail.tolist()
        bones.append(bone)
    for i, parent in enumerate(parents):
        if parent >= 0:
            bones[i].parent = bones[parent]
            bones[i].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    for i, name in enumerate(names):
        mesh_obj.vertex_groups.new(name=name)
    for v in range(len(vertices)):
        for k in range(index.shape[1]):
            if weights[v, k] > 1e-6:
                mesh_obj.vertex_groups[int(index[v, k])].add([v], float(weights[v, k]), "REPLACE")
    modifier = mesh_obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = arm
    mesh_obj.parent = arm

    # Rest matrices of the edit bones (armature space == world space here).
    rest = {b.name: b.matrix_local.copy() for b in armature.bones}
    arm.animation_data_create()
    action = bpy.data.actions.new(f"forge_{args.action}")
    arm.animation_data.action = action
    scene.render.fps = int(round(fps))
    scene.frame_start, scene.frame_end = 1, world.shape[0]
    order = [i for i in range(len(names))]
    depth = {i: 0 for i in order}
    for i in order:
        p = parents[i]
        while p >= 0:
            depth[i] += 1
            p = parents[p]
    order.sort(key=lambda i: depth[i])
    for t in range(world.shape[0]):
        scene.frame_set(t + 1)
        for i in order:
            pose_bone = arm.pose.bones[names[i]]
            # world[t, i] maps the rest translation-to-head frame; carry the bone's own rest orientation.
            target = Matrix(world[t, i].tolist())
            rest_matrix = rest[names[i]]
            translation_frame = Matrix.Translation(rest_matrix.translation)
            pose_bone.matrix = target @ translation_frame.inverted() @ rest_matrix
            bpy.context.view_layer.update()
            pose_bone.keyframe_insert("location", frame=t + 1)
            pose_bone.rotation_mode = "QUATERNION"
            pose_bone.keyframe_insert("rotation_quaternion", frame=t + 1)
    pre_export = []
    for t in sorted({0, world.shape[0] // 2, world.shape[0] - 1}):
        scene.frame_set(t + 1)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = mesh_obj.evaluated_get(depsgraph).to_mesh()
        co = np.empty(len(evaluated.vertices) * 3)
        evaluated.vertices.foreach_get("co", co)
        mesh_obj.evaluated_get(depsgraph).to_mesh_clear()
        co = co.reshape(-1, 3) @ np.array(mesh_obj.matrix_world)[:3, :3].T + np.array(mesh_obj.matrix_world)[:3, 3]
        pre_export.append(float(np.linalg.norm(co - _skin(vertices, index, weights, heads, world[t]), axis=1).max() / height))
    bpy.ops.export_scene.gltf(filepath=str(args.out), export_format="GLB", export_animations=True, export_skins=True,
                              export_yup=True, use_selection=False, export_animation_mode="ACTIVE_ACTIONS")

    # Reimport and compare evaluated vertices at a few frames.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.import_scene.gltf(filepath=str(args.out))
    imported = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
    imported.sort(key=lambda o: -len(o.data.vertices))
    imported_arm = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    report = {"glb": str(args.out), "bones": len(imported_arm[0].data.bones) if imported_arm else 0,
              "skinned_meshes": len(imported), "frames": int(world.shape[0])}
    errors = []
    if imported and imported_arm:
        obj = imported[0]
        report["actions"] = [a.name for a in bpy.data.actions]
        if imported_arm[0].animation_data is None or imported_arm[0].animation_data.action is None or                 args.action not in imported_arm[0].animation_data.action.name:
            imported_arm[0].animation_data_create()
            imported_arm[0].animation_data.action = next((a for a in bpy.data.actions if args.action in a.name), bpy.data.actions[0])
        # glTF splits vertices at seams: map each imported vertex to an original by its rest position.
        matrix = np.array(obj.matrix_world)
        base = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", base)
        base = base.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        key = lambda p: tuple(np.round(p / (height * 1e-4)).astype(np.int64))  # glTF stores float32
        lookup = {key(p): i for i, p in enumerate(vertices)}
        mapping = np.array([lookup.get(key(p), -1) for p in base])
        report["mapped_vertices"] = float(np.mean(mapping >= 0))
        for t in sorted({0, world.shape[0] // 2, world.shape[0] - 1}):
            scene.frame_set(t + 1)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = obj.evaluated_get(depsgraph).to_mesh()
            co = np.empty(len(evaluated.vertices) * 3)
            evaluated.vertices.foreach_get("co", co)
            obj.evaluated_get(depsgraph).to_mesh_clear()
            co = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            expected = _skin(vertices, index, weights, heads, world[t])
            ok = mapping >= 0
            errors.append(float(np.linalg.norm(co[ok] - expected[mapping[ok]], axis=1).max() / height) if ok.any() else None)
    report["max_vertex_error_fraction"] = errors
    report["pre_export_error_fraction"] = pre_export
    report["ok"] = bool(report["bones"] == len(names) and errors and report.get("mapped_vertices", 0) > 0.99
                        and all(e is not None and e < 2e-3 for e in errors))
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    if not report["ok"]:
        sys.exit(3)


def _skin(vertices, index, weights, heads, world_t):
    rest = np.tile(np.eye(4), (len(heads), 1, 1))
    rest[:, :3, 3] = heads
    skinning = world_t @ np.linalg.inv(rest)
    homogeneous = np.concatenate([vertices, np.ones((len(vertices), 1))], axis=1)
    result = np.zeros_like(vertices)
    for k in range(index.shape[1]):
        m = skinning[index[:, k]]
        result += np.einsum("nij,nj->ni", m[:, :3, :], homogeneous) * weights[:, k:k + 1]
    return result


if __name__ == "__main__":
    main()
