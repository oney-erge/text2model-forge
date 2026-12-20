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
from mathutils.bvhtree import BVHTree


def inside_surface(tree, point, ray=(1.0, 0.137, 0.071)):
    """Odd ray crossing for a closed evaluated triangle surface."""
    origin = Vector(point)
    direction = Vector(ray).normalized()
    for hits in range(64):
        hit, _, _, _ = tree.ray_cast(origin, direction)
        if hit is None:
            return bool(hits % 2)
        origin = hit + direction * 1e-5
    raise ValueError("cloth collision ray did not exit the body surface")


def surface_parity_votes(tree, point):
    # A ray through a seam or almost tangent triangle may disagree with other
    # directions. Keep that uncertainty visible instead of treating it as a
    # measured penetration depth on a reconstructed mesh.
    directions = (
        (1.0, 0.137, 0.071),
        (-1.0, 0.317, 0.173),
        (0.13, 1.0, 0.47),
        (0.27, -1.0, 0.19),
        (0.19, 0.23, 1.0),
    )
    return sum(inside_surface(tree, point, direction) for direction in directions)


def activate(owner, name):
    if owner.animation_data is None:
        return
    own = []
    for track in owner.animation_data.nla_tracks:
        for strip in track.strips:
            if strip.action and (
                strip.action.name.startswith(name) or track.name == name
            ):
                own.append((strip.action, getattr(strip, "action_slot", None)))
        track.mute = True
    if own:
        action, slot = own[0]
        owner.animation_data.action = action
        if slot is not None:
            owner.animation_data.action_slot = slot
        return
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
    if args.quick_review:
        if args.out.exists():
            raise ValueError("use a new review folder")
        if args.contacts or args.cloth_collision:
            raise ValueError("run dense contact and collision checks separately")
        args.sample_fps = 4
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
    for mesh in meshes:
        if mesh.data.shape_keys:
            activate(mesh.data.shape_keys, args.clip)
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
    if args.cloth_collision and cape is None:
        raise ValueError("cloth collision check requires a cloth object")
    deps = bpy.context.evaluated_depsgraph_get()

    def evaluated(obj):
        posed = obj.evaluated_get(deps)
        vertices = np.empty(len(posed.data.vertices) * 3, dtype=np.float32)
        posed.data.vertices.foreach_get("co", vertices)
        matrix = np.array(posed.matrix_world)
        return vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]

    rest_edges = []
    for mesh in meshes:
        indices = np.empty(len(mesh.data.edges) * 2, dtype=np.int32)
        mesh.data.edges.foreach_get("vertices", indices)
        edges = indices.reshape(-1, 2)
        xyz = np.empty(len(mesh.data.vertices) * 3, dtype=np.float32)
        mesh.data.vertices.foreach_get("co", xyz)
        base = xyz.reshape(-1, 3).astype(float)
        lengths = np.linalg.norm(base[edges[:, 0]] - base[edges[:, 1]], axis=1)
        valid = lengths > 1e-5
        rest_edges.append((edges[valid], lengths[valid]))
    contact_windows = []
    foot_sites = {}
    if args.contacts:
        windows = json.loads(args.contacts.read_text(encoding="utf-8"))["windows"]
        for name in sorted({window["foot"] for window in windows}):
            measured = []
            for mesh_id, mesh in enumerate(meshes):
                group = mesh.vertex_groups.get(name)
                if group is None:
                    continue
                for vertex in mesh.data.vertices:
                    if any(
                        g.group == group.index and g.weight > 0.35
                        for g in vertex.groups
                    ):
                        # The aligned reference skin imports its bind vertices in
                        # Blender Z-up coordinates. The armature's animated parent
                        # transform must not change which rest vertices form a sole.
                        measured.append((mesh_id, vertex.index, tuple(vertex.co)))
            if len(measured) < 3:
                raise ValueError(f"no independent foot surface for {name}")
            positions = np.array([v[2] for v in measured])
            _, unique = np.unique(np.round(positions, 6), axis=0, return_index=True)
            positions = positions[unique]
            sites = [(measured[i][0], measured[i][1]) for i in unique]
            sole = positions[:, 2] <= np.quantile(positions[:, 2], 0.15)
            foot_sites[name] = (sites, sole)
        contact_windows = [
            {**window, "positions": [], "heights": []} for window in windows
        ]
    floor = []
    stretch = []
    grips = []
    angles = []
    cloth = []
    cloth_collision = []
    body_faces = (
        [np.array([tuple(p.vertices) for p in mesh.data.polygons]) for mesh in meshes]
        if args.cloth_collision
        else []
    )
    cape_faces = (
        np.array([tuple(p.vertices) for p in cape.data.polygons])
        if args.cloth_collision
        else None
    )
    root_initial = None
    cloth_initial = None
    grip_initial = None
    count = math.ceil(args.duration * args.sample_fps) + 1
    for t in np.linspace(0, args.duration, count):
        frame = t * 60
        scene.frame_set(int(frame), subframe=frame - int(frame))
        bpy.context.view_layer.update()
        root = np.array(arm.matrix_world @ arm.pose.bones[args.root].head)
        if root_initial is None:
            root_initial = root
        coordinates = [evaluated(o) for o in meshes]
        for window in contact_windows:
            if window["start_s"] - 1e-6 <= t <= window["end_s"] + 1e-6:
                sites, sole = foot_sites[window["foot"]]
                foot = np.array([coordinates[m][v] for m, v in sites])
                window["positions"].append(foot[sole, :2].mean(axis=0))
                window["heights"].append(float(foot[:, 2].min()))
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
            posed_cape = evaluated(cape)
            points = posed_cape - root
            if cloth_initial is None:
                cloth_initial = points.copy()
            cloth.append(float(np.linalg.norm(points - cloth_initial, axis=1).max()))
            if args.cloth_collision:
                cape_tree = BVHTree.FromPolygons(
                    posed_cape.tolist(), cape_faces.tolist(), all_triangles=True
                )
                depth = 0.0
                overlaps = 0
                ambiguous = 0
                max_ambiguous_distance = 0.0
                for coordinates_body, faces in zip(coordinates, body_faces):
                    tree = BVHTree.FromPolygons(
                        coordinates_body.tolist(), faces.tolist(), all_triangles=True
                    )
                    overlaps += len(tree.overlap(cape_tree))
                    for point in posed_cape:
                        votes = surface_parity_votes(tree, point)
                        if votes:
                            location, _, _, distance = tree.find_nearest(Vector(point))
                            if location is not None:
                                if votes >= 3:
                                    depth = max(depth, float(distance))
                                if votes < 5:
                                    ambiguous += 1
                                    max_ambiguous_distance = max(
                                        max_ambiguous_distance, float(distance)
                                    )
                cloth_collision.append(
                    (float(t), overlaps, depth, ambiguous, max_ambiguous_distance)
                )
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
    if contact_windows:
        records = []
        for window in contact_windows:
            points = np.asarray(window.pop("positions"))
            heights = np.asarray(window.pop("heights"))
            if not len(points):
                raise ValueError("contact window has no playback sample")
            records.append(
                {
                    **window,
                    "samples": len(points),
                    "max_slip_m": float(
                        np.linalg.norm(points - points[0], axis=1).max()
                    ),
                    "max_clearance_error_m": float(abs(heights - 0.001).max()),
                }
            )
        report["walk_contacts"] = {
            "windows": records,
            "max_slip_m": max(r["max_slip_m"] for r in records),
            "max_clearance_error_m": max(r["max_clearance_error_m"] for r in records),
        }
    if cloth_collision:
        worst = max(cloth_collision, key=lambda row: row[2])
        report["cloth_body_collision"] = {
            "samples": len(cloth_collision),
            "frames_with_triangle_overlap": sum(row[1] > 0 for row in cloth_collision),
            "max_overlapping_triangle_pairs": max(row[1] for row in cloth_collision),
            "frames_with_interior_vertices": sum(row[2] > 0 for row in cloth_collision),
            "max_vertex_interior_depth_m": worst[2],
            "worst_depth_time_s": worst[0],
            "frames_with_ray_parity_disagreement": sum(
                row[3] > 0 for row in cloth_collision
            ),
            "max_vertices_with_ray_parity_disagreement": max(
                row[3] for row in cloth_collision
            ),
            "max_disputed_vertex_surface_distance_m": max(
                row[4] for row in cloth_collision
            ),
            "interior_ray_votes_required": 3,
            "interior_ray_directions": 5,
        }
    if args.quick_review:
        # Include the sampled maximum strain instead of relying on two endpoints
        # which may even be identical poses in a looping animation.
        times = np.linspace(0, args.duration, count)
        worst = float(times[np.argmax(stretch)])
        snapshots = [
            ("front", 0.0), ("side", args.duration * 0.31),
            ("back", args.duration * 0.63), ("front", worst),
        ]
        if args.prop:
            snapshots.append(("grip", worst))
        report.update(
            review="sparse diagnostic only", visual_approval=False,
            worst_sampled_strain_time_s=worst,
            frames=[{"file": f"{i:02}-{view}.png", "seconds": at, "view": view}
                    for i, (view, at) in enumerate(snapshots)],
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "playback.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report), flush=True)
    if args.render_frames <= 0 and not args.quick_review:
        return
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 6 if args.quick_review else 12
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
    camera.data.ortho_scale = args.camera_scale
    bpy.ops.object.light_add(type="AREA")
    light = bpy.context.object
    light.data.energy = 450
    light.data.size = 3
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, -0.002))
    floor_obj = bpy.context.object
    material = bpy.data.materials.new("Floor")
    material.diffuse_color = (0.07, 0.09, 0.12, 1)
    floor_obj.data.materials.append(material)
    offsets = {"front": (2.8, -5, 1.1), "side": (5, 0, 1.1),
               "back": (2.8, 5, 1.1), "grip": (-3 if args.socket == "hand_r" else 3, -5, 1)}
    if not args.quick_review:
        snapshots = [(args.view, t) for t in np.linspace(0, args.duration, args.render_frames)]
    for index, (view, t) in enumerate(snapshots):
        frame = t * 60
        scene.frame_set(int(frame), subframe=frame - int(frame))
        root = arm.matrix_world @ arm.pose.bones[args.root].head
        centre = Vector(
            (root.x, root.y, args.camera_height + max(0.0, root.z - args.camera_height))
        )
        if view == "grip":
            centre = arm.matrix_world @ arm.pose.bones[args.socket].head
            camera.data.ortho_scale = args.camera_scale * 0.25
        camera.location = centre + Vector(offsets[view])
        camera.rotation_euler = (
            (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
        )
        light.location = centre + Vector((-2, -3, 4))
        light.rotation_euler = (
            (centre - light.location).to_track_quat("-Z", "Y").to_euler()
        )
        name = report["frames"][index]["file"] if args.quick_review else f"pose-{index:03d}.png"
        scene.render.filepath = str((args.out / name).resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--sample-fps", type=int, default=120)
    parser.add_argument("--root", default="pelvis")
    parser.add_argument("--prop")
    parser.add_argument("--socket")
    parser.add_argument("--cloth")
    parser.add_argument("--contacts", type=Path)
    parser.add_argument("--cloth-collision", action="store_true")
    parser.add_argument("--render-frames", type=int, default=0)
    parser.add_argument("--quick-review", action="store_true",
                        help="sample at 4 Hz and render front, side, back, worst strain and optional grip")
    parser.add_argument("--camera-scale", type=float, default=2.65)
    parser.add_argument("--camera-height", type=float, default=1.0)
    parser.add_argument("--view", choices=("front", "side", "back"), default="front")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args(sys.argv[sys.argv.index("--") + 1 :]))
