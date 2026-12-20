"""Independent Blender playback measurements and CPU renders for an authored GLB."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def activate(owner, name):
    if owner.animation_data is None:
        return
    for track in owner.animation_data.nla_tracks:
        track.mute = True
    kind = "KEY" if isinstance(owner, bpy.types.Key) else "OBJECT"
    candidates = [
        a for a in bpy.data.actions if a.name.startswith(name) and a.id_root == kind
    ]
    if candidates:
        action = candidates[0]
        owner.animation_data.action = action
        if action.slots:
            owner.animation_data.action_slot = action.slots[0]


def run(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 60
    bpy.ops.import_scene.gltf(filepath=str(args.source.resolve()))
    arm = next(o for o in scene.objects if o.type == "ARMATURE")
    activate(arm, args.clip)
    meshes = [
        o
        for o in scene.objects
        if o.type == "MESH"
        and any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)
    ]
    if not meshes:
        raise ValueError("no imported skin")
    cape = (
        next((o for o in scene.objects if o.name == args.cloth), None)
        if args.cloth
        else None
    )
    weapon = (
        next((o for o in scene.objects if o.name == args.prop), None)
        if args.prop
        else None
    )
    if args.cloth and (cape is None or cape.data.shape_keys is None):
        raise ValueError("missing morph cloth")
    if args.prop and (
        weapon is None or weapon.parent != arm or weapon.parent_bone != args.socket
    ):
        raise ValueError("missing rigid prop or socket")
    if cape:
        activate(cape.data.shape_keys, args.clip)
    deps = bpy.context.evaluated_depsgraph_get()

    def evaluated(obj):
        posed = obj.evaluated_get(deps)
        vertices = np.empty(len(posed.data.vertices) * 3, dtype=np.float32)
        posed.data.vertices.foreach_get("co", vertices)
        matrix = np.array(posed.matrix_world)
        return vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]

    rest_edges = []
    for mesh in meshes:
        edges = np.array([tuple(e.vertices) for e in mesh.data.edges])
        base = np.array([tuple(v.co) for v in mesh.data.vertices])
        lengths = np.linalg.norm(base[edges[:, 0]] - base[edges[:, 1]], axis=1)
        valid = lengths > 1e-5
        rest_edges.append((edges[valid], lengths[valid]))
    floor = []
    stretch = []
    grips = []
    angles = []
    cloth = []
    root_initial = None
    cloth_initial = None
    grip_initial = None
    count = math.ceil(args.duration * 120) + 1
    for t in np.linspace(0, args.duration, count):
        frame = t * 60
        scene.frame_set(int(frame), subframe=frame - int(frame))
        bpy.context.view_layer.update()
        root = np.array(arm.matrix_world @ arm.pose.bones[args.root].head)
        if root_initial is None:
            root_initial = root
        coordinates = [evaluated(o) for o in meshes]
        floor.append(min(float(points[:, 2].min()) for points in coordinates))
        deviation = []
        for points, (edges, lengths) in zip(coordinates, rest_edges):
            deviation.append(
                np.abs(
                    np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
                    / lengths
                    - 1
                )
            )
        stretch.append(float(np.percentile(np.concatenate(deviation), 99)))
        if weapon:
            hand = arm.matrix_world @ arm.pose.bones[args.socket].matrix
            relative = hand.inverted() @ weapon.matrix_world
            if grip_initial is None:
                grip_initial = relative.copy()
            grips.append((relative.translation - grip_initial.translation).length)
            angle = math.degrees(
                relative.to_quaternion()
                .rotation_difference(grip_initial.to_quaternion())
                .angle
            )
            angles.append(min(angle, 360.0 - angle))
        if cape:
            points = evaluated(cape) - root
            if cloth_initial is None:
                cloth_initial = points.copy()
            cloth.append(float(np.linalg.norm(points - cloth_initial, axis=1).max()))
    report = {
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "samples": count,
        "bones": len(arm.data.bones),
        "duration_s": args.duration,
        "max_body_floor_penetration_m": max(0.0, -min(floor)),
        "min_body_surface_m": min(floor),
        "worst_body_edge_stretch_p99": max(stretch),
        "max_grip_drift_m": max(grips, default=None),
        "max_grip_angle_deg": max(angles, default=None),
        "max_cloth_displacement_m": max(cloth, default=None),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "playback.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report), flush=True)
    if args.render_frames <= 0:
        return
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 420
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        0.36,
        0.42,
        0.53,
        1,
    )
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.85
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.65
    bpy.ops.object.light_add(type="AREA")
    light = bpy.context.object
    light.data.energy = 450
    light.data.size = 3
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, -0.002))
    floor_obj = bpy.context.object
    material = bpy.data.materials.new("Floor")
    material.diffuse_color = (0.07, 0.09, 0.12, 1)
    floor_obj.data.materials.append(material)
    for index, t in enumerate(np.linspace(0, args.duration, args.render_frames)):
        scene.frame_set(round(t * 60))
        root = arm.matrix_world @ arm.pose.bones[args.root].head
        centre = Vector((root.x, root.y, 1.0 + max(0.0, root.z - 1.0)))
        camera.location = centre + Vector((2.8, -5, 1.1))
        camera.rotation_euler = (
            (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
        )
        light.location = centre + Vector((-2, -3, 4))
        light.rotation_euler = (
            (centre - light.location).to_track_quat("-Z", "Y").to_euler()
        )
        scene.render.filepath = str((args.out / f"pose-{index:03d}.png").resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--root", default="pelvis")
    parser.add_argument("--prop")
    parser.add_argument("--socket")
    parser.add_argument("--cloth")
    parser.add_argument("--render-frames", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args(sys.argv[sys.argv.index("--") + 1 :]))
