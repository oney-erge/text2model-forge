"""Render and export one experimental kinematic search on its original Blender rig.

Run Blender with the source .blend already open, --python this file, followed
by -- --armature NAME --report SEARCH.json --output-dir NEW_DIRECTORY.
This diagnostic is not a Studio worker, motion qualification, or release gate.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_worker as worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--armature", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=384)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.output_dir.exists():
        raise ValueError("output directory must be new")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("status") not in {"target_reached", "target_unmet"} or not report.get("best", {}).get("feasible"):
        raise ValueError("a feasible recorded candidate is required")
    source = Path(bpy.data.filepath)
    if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != report["rig"]["source_sha256"]:
        raise ValueError("open the exact source Blender file recorded in the graph")
    graph_hash = hashlib.sha256(json.dumps(report["rig"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if graph_hash != report["rig_sha256"]:
        raise ValueError("report rig digest does not match the embedded graph")
    arm = bpy.data.objects.get(args.armature)
    if not arm or arm.type != "ARMATURE":
        raise ValueError("armature does not exist")
    joints = {item["joint_id"]: item for item in report["rig"]["joints"]}
    samples = report["trajectory_samples"]
    if len(samples) < 2 or len(samples) > 1000:
        raise ValueError("report must contain 2 to 1000 trajectory samples")
    for sample in samples:
        for name, value in sample["joint_values"].items():
            joint = joints.get(name)
            if not joint or name not in arm.pose.bones or joint["kind"] not in {"revolute", "prismatic"}:
                raise ValueError(f"unsupported joint {name}")
            if not math.isfinite(value) or not joint["lower"] <= value <= joint["upper"]:
                raise ValueError(f"joint {name} exceeds its limits")

    args.output_dir.mkdir(parents=True)
    arm.animation_data_clear()
    for existing in list(bpy.data.actions):
        existing.use_fake_user = False
        bpy.data.actions.remove(existing)
    for bone in arm.pose.bones:
        bone.matrix_basis.identity()
    arm.animation_data_create()
    action = bpy.data.actions.new(name="EXPERIMENTAL_kinematic_search")
    action.use_fake_user = True
    arm.animation_data.action = action
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = len(samples)
    scene.render.fps = max(1, round((len(samples) - 1) / report["request"]["duration_seconds"]))
    for frame, sample in enumerate(samples, start=1):
        scene.frame_set(frame)
        for name, value in sample["joint_values"].items():
            joint = joints[name]
            bone = arm.pose.bones[name]
            axis = Vector(joint["axis"])
            if joint["kind"] == "revolute":
                bone.rotation_mode = "QUATERNION"
                bone.rotation_quaternion = Quaternion(axis, value)
                bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=name)
            else:
                bone.location = axis * value
                bone.keyframe_insert(data_path="location", frame=frame, group=name)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    bounds = worker._scene_bounds()
    frames = sorted({1, 1 + (len(samples) - 1) // 4, 1 + (len(samples) - 1) // 2,
                     1 + 3 * (len(samples) - 1) // 4, len(samples)})
    for frame in frames:
        scene.frame_set(frame)
        worker.render_diagnostics(args.output_dir, f"pose_{frame:03d}", size=args.size, bounds_override=bounds, render_materials=True)
    scene.frame_set(1)
    worker._remove_diagnostic_objects()
    output_blend = args.output_dir / "UNQUALIFIED_search_trial.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(output_blend))
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.type in {"MESH", "ARMATURE"}:
            obj.select_set(True)
    bpy.context.view_layer.objects.active = arm
    output_glb = args.output_dir / "UNQUALIFIED_search_trial.glb"
    bpy.ops.export_scene.gltf(filepath=str(output_glb), export_format="GLB", use_selection=True, export_animations=True)
    driven = sorted({name for sample in samples for name in sample["joint_values"]})
    primitive = report["request"].get("primitive", "smoothstep")
    result = {"source_sha256": report["rig"]["source_sha256"], "report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
              "frames": frames, "fps": scene.render.fps, "status": "unqualified_diagnostic",
              "primitive": primitive, "cycles": report["request"].get("cycles", 1), "driven_joints": driven,
              "limitations": [f"This is a {primitive} kinematic search over {len(samples)} frames and {len(driven)} joints, not a qualified animation.",
                              "The joint axis and limits require independent evidence.", "GLB reimport and engine compatibility have not been verified."]}
    (args.output_dir / "trial.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("UNQUALIFIED diagnostic written to", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
