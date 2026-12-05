"""Create an unqualified Blender rig and single-joint probe from UniRig output."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_worker as worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--joint-index", type=int)
    parser.add_argument("--program", type=Path, help="Optional explicit joint channels and key values")
    parser.add_argument("--rigid-regions", type=Path, help="Reviewed boolean vertex masks in the reference mesh")
    parser.add_argument("--reference-mesh", type=Path, help="Reference NPZ with xyz array for validating mask correspondence")
    parser.add_argument("--angle", type=float, default=0.5)
    parser.add_argument("--size", type=int, default=384)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.output_dir.exists():
        raise ValueError("output directory must be new")
    with np.load(args.rig, allow_pickle=False) as data:
        vertices, faces, joints, tails, parents, weights = [data[name] for name in
            ("vertices", "faces", "joints", "tails", "parents", "weights")]
    if weights.shape != (len(vertices), len(joints)) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("invalid predicted weights")
    if not np.allclose(weights.sum(axis=1), 1, atol=1e-4):
        raise ValueError("predicted weights are not normalized")
    if joints.shape != tails.shape or joints.shape[1] != 3 or len(parents) != len(joints):
        raise ValueError("invalid predicted skeleton")
    if (args.program is None) == (args.joint_index is None):
        raise ValueError("supply exactly one of --program or --joint-index")
    if args.program is None:
        if not (0 <= args.joint_index < len(joints)) or not math.isfinite(args.angle) or abs(args.angle) > math.pi:
            raise ValueError("invalid probe joint or angle")
        channels = [{"joint_index": args.joint_index, "axis": [0, 0, 1],
                     "keys": [[0, 0], [1, args.angle]], "interpolation": "smoothstep"}]
        program_name = "UNQUALIFIED_single_joint_probe"
    else:
        program = json.loads(args.program.read_text(encoding="utf-8"))
        if set(program) != {"name", "channels"} or not isinstance(program["name"], str):
            raise ValueError("program must contain only name and channels")
        channels = program["channels"]
        if not isinstance(channels, list) or not 1 <= len(channels) <= 64:
            raise ValueError("program must contain 1 to 64 channels")
        seen = set()
        for channel in channels:
            if set(channel) != {"joint_index", "axis", "keys"}:
                raise ValueError("each channel requires joint_index, axis and keys")
            index, axis, keys = channel["joint_index"], channel["axis"], channel["keys"]
            if not isinstance(index, int) or not 0 <= index < len(joints) or index in seen:
                raise ValueError("program references a duplicate or unknown joint")
            seen.add(index)
            if len(axis) != 3 or not all(math.isfinite(x) for x in axis) or not math.isclose(sum(x*x for x in axis), 1, abs_tol=1e-5):
                raise ValueError("channel axis must be a finite unit vector")
            if len(keys) < 2 or any(len(key) != 2 or not all(math.isfinite(x) for x in key) or abs(key[1]) > math.pi for key in keys):
                raise ValueError("channel keys must be finite [time fraction, angle] pairs")
            times = [key[0] for key in keys]
            if times[0] != 0 or times[-1] != 1 or any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError("channel key times must strictly increase from 0 to 1")
        program_name = "UNQUALIFIED_" + program["name"][:80]
    if any(parent >= i or parent < -1 for i, parent in enumerate(parents)) or sum(parents == -1) != 1:
        raise ValueError("predicted hierarchy is not an ordered single-root tree")
    if not (np.isfinite(vertices).all() and np.isfinite(joints).all() and np.isfinite(tails).all()):
        raise ValueError("nonfinite geometry or joints")
    if np.any(np.linalg.norm(joints - tails, axis=1) < 1e-6):
        raise ValueError("a predicted bone has zero length")
    if bool(args.rigid_regions) != bool(args.reference_mesh):
        raise ValueError("rigid masks require the corresponding reference mesh")
    regions = {}
    correspondence = None
    if args.rigid_regions:
        with np.load(args.reference_mesh, allow_pickle=False) as data:
            reference = np.asarray(data["xyz"], dtype=np.float64)
        if reference.shape != vertices.shape or not np.isfinite(reference).all():
            raise ValueError("reference vertices must match the model-input vertex count")
        ref_center = reference.mean(axis=0)
        model_center = vertices.mean(axis=0)
        centered = reference - ref_center
        denominator = float(np.sum(centered * centered))
        if denominator <= 0:
            raise ValueError("reference mesh has no spatial extent")
        scale = float(np.sum(centered * (vertices - model_center)) / denominator)
        error = float(np.linalg.norm(centered * scale + model_center - vertices, axis=1).max())
        extent = float(np.linalg.norm(np.ptp(vertices, axis=0)))
        if scale <= 0 or error > max(1e-7, extent * 1e-5):
            raise ValueError("reference vertices do not correspond to the model input")
        with np.load(args.rigid_regions, allow_pickle=False) as data:
            regions = {name: data[name] for name in data.files}
        if any(mask.dtype != np.bool_ or mask.shape != (len(vertices),) or mask.sum() < 3 for mask in regions.values()):
            raise ValueError("each rigid region must be a boolean mask with at least three vertices")
        correspondence = {"scale": scale, "max_error": error,
                          "reference_sha256": hashlib.sha256(args.reference_mesh.read_bytes()).hexdigest(),
                          "regions_sha256": hashlib.sha256(args.rigid_regions.read_bytes()).hexdigest()}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("UniRigInputMesh")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new("UniRigInputMesh", mesh)
    bpy.context.scene.collection.objects.link(obj)
    arm_data = bpy.data.armatures.new("UniRigPredictedSkeleton")
    arm = bpy.data.objects.new("UniRigPredictedSkeleton", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bones = []
    for index, (head, tail, parent) in enumerate(zip(joints, tails, parents)):
        bone = arm_data.edit_bones.new(f"bone_{index}")
        bone.head, bone.tail = Vector(head), Vector(tail)
        if parent >= 0:
            bone.parent = bones[int(parent)]
        bones.append(bone)
    bpy.ops.object.mode_set(mode="OBJECT")
    for index in range(len(joints)):
        group = obj.vertex_groups.new(name=f"bone_{index}")
        for vertex in np.flatnonzero(weights[:, index] > 0):
            group.add([int(vertex)], float(weights[vertex, index]), "REPLACE")
    modifier = obj.modifiers.new("UniRig skin", "ARMATURE")
    modifier.object = arm
    obj.parent = arm
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end, scene.render.fps = 1, 31, 30
    arm.animation_data_create()
    action = bpy.data.actions.new(program_name)
    arm.animation_data.action = action
    action.use_fake_user = True
    for channel in channels:
        arm.pose.bones[f"bone_{channel['joint_index']}"].rotation_mode = "QUATERNION"
    for frame in range(1, 32):
        t = (frame - 1) / 30
        for channel in channels:
            bone = arm.pose.bones[f"bone_{channel['joint_index']}"]
            keys = channel["keys"]
            if channel.get("interpolation") == "smoothstep":
                value = args.angle * t * t * (3 - 2 * t)
            else:
                value = float(np.interp(t, [key[0] for key in keys], [key[1] for key in keys]))
            bone.rotation_quaternion = Quaternion(Vector(channel["axis"]), value)
            bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=bone.name)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    bounds = worker._scene_bounds()
    spec = importlib.util.spec_from_file_location("forge_deformation", Path(__file__).resolve().parents[2] / "src/text2model_forge/articulation/deformation.py")
    deformation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deformation)
    rigidity_spec = importlib.util.spec_from_file_location("forge_rigidity", Path(__file__).resolve().parents[2] / "src/text2model_forge/articulation/rigidity.py")
    rigidity = importlib.util.module_from_spec(rigidity_spec)
    rigidity_spec.loader.exec_module(rigidity)
    edges = np.array([edge.vertices[:] for edge in mesh.edges], dtype=np.int32)
    measures = []
    args.output_dir.mkdir(parents=True)
    visual_frames = {1, 8, 16, 23, 31}
    for frame in range(1, 32):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        posed_mesh = evaluated.to_mesh()
        try:
            posed = np.empty(len(vertices) * 3, dtype=np.float32)
            posed_mesh.vertices.foreach_get("co", posed)
            strain = deformation.edge_strain(vertices, posed.reshape(-1, 3), edges)
            posed = posed.reshape(-1, 3)
            rigid_reports = {}
            for name, mask in regions.items():
                residual = rigidity.rigid_residual(vertices[mask], posed[mask])
                diameter = float(np.linalg.norm(np.ptp(vertices[mask], axis=0)))
                residual["region_bbox_diagonal"] = diameter
                residual["rms_over_bbox_diagonal"] = residual["rms_error"] / diameter
                rigid_reports[name] = residual
            measures.append({"frame": frame, **strain, "rigid_regions": rigid_reports})
        finally:
            evaluated.to_mesh_clear()
        if frame in visual_frames:
            worker.render_diagnostics(args.output_dir, f"pose_{frame:03d}", size=args.size, bounds_override=bounds)
    scene.frame_set(1)
    worker._remove_diagnostic_objects()
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output_dir / "UNQUALIFIED_unirig_probe.blend"))
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    glb = args.output_dir / "UNQUALIFIED_unirig_probe.glb"
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", use_selection=True,
                              export_animations=True, export_all_influences=True)
    report = {"input_sha256": hashlib.sha256(args.rig.read_bytes()).hexdigest(),
              "program_name": program_name, "channels": channels,
              "vertices": len(vertices), "bones": len(joints), "frames": measures, "mask_correspondence": correspondence,
              "worst_frame": max(measures, key=lambda m: m["edge_length_share_over_twice_rest_length"]),
              "status": "unqualified_diagnostic", "glb_sha256": hashlib.sha256(glb.read_bytes()).hexdigest(),
              "limitations": ["Diagnostic joint channels; no anatomical limits or intended action validated.",
                              "Predicted skin uses the model-input mesh and normalized coordinates; texture and source correspondence need review.",
                              "No grip, collision, visual-quality or exported-animation compatibility approval."]}
    (args.output_dir / "trial.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Unqualified learned-rig probe:", json.dumps(report["worst_frame"]), flush=True)


if __name__ == "__main__":
    main()
