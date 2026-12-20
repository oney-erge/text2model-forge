"""Independent Blender playback measurements and CPU renders for an authored GLB."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


def inside_surface(tree, point, ray=(1.0, 0.137, 0.071)):
    """Odd ray crossing for a closed evaluated triangle surface."""
    from mathutils import Vector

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
        raise ValueError(f"missing animation data for {name}")
    own = []
    for track in owner.animation_data.nla_tracks:
        for strip in track.strips:
            if strip.action and (strip.action.name == name or track.name == name):
                own.append((strip.action, getattr(strip, "action_slot", None)))
        track.mute = True
    if not own and owner.animation_data.action and owner.animation_data.action.name == name:
        return
    if len(own) != 1:
        raise ValueError(f"missing or ambiguous animation {name} on the imported object")
    action, slot = own[0]
    owner.animation_data.action = action
    if slot is not None:
        owner.animation_data.action_slot = slot


def camera_offsets(socket):
    # In Blender's Z-up frame the actor faces -Y and its left is +X.
    side = -1 if socket == "hand_r" else 1
    return {"front": (side * 2.4, -5, 1), "side": (side * 5, -.8, .9),
            "back": (-side * 2.8, 5, 1.1), "grip": (side * 3, -5, 1),
            "oblique": (side * 4.7, -3.3, 1)}


def overlap_candidates(points, faces, low, high):
    """Reject a face only when all three vertices are outside the same box plane."""
    flags = np.zeros(len(points), np.uint8)
    for axis in range(3):
        flags |= (points[:, axis] < low[axis]).astype(np.uint8) << (2 * axis)
        flags |= (points[:, axis] > high[axis]).astype(np.uint8) << (2 * axis + 1)
    a, b, c = faces.T
    return faces[(flags[a] & flags[b] & flags[c]) == 0]


def _triangles(mesh):
    faces = np.empty(len(mesh.data.polygons) * 3, dtype=np.int32)
    mesh.data.polygons.foreach_get("vertices", faces)
    return faces.reshape(-1, 3)


def _outside_hand(mesh, socket):
    """Only triangles wholly belonging to the gripping hand may touch the hilt."""
    faces = _triangles(mesh)
    group = mesh.vertex_groups.get(socket)
    if group is None:
        return faces
    hand = np.fromiter(
        (any(g.group == group.index and g.weight > .5 for g in v.groups) for v in mesh.data.vertices),
        dtype=bool, count=len(mesh.data.vertices),
    )
    return faces[~hand[faces].all(axis=1)]


def _overlaps(weapon_tree, bounds, transform, points, faces):
    from mathutils.bvhtree import BVHTree

    local = points @ transform[:3, :3].T + transform[:3, 3]
    selected = overlap_candidates(local, faces, *bounds)
    if not len(selected):
        return 0
    # Build the moving tree only for the nearby patch of the evaluated skin.
    vertices, indices = np.unique(selected, return_inverse=True)
    tree = BVHTree.FromPolygons(local[vertices].tolist(), indices.reshape(-1, 3).tolist(), all_triangles=True)
    return len(weapon_tree.overlap(tree))


def boot_flight(times, heights, phase):
    """Observe both sole surfaces. Phase events add irregular samples to the playback clock."""
    active = (times >= phase["start"] - 1e-6) & (times <= phase["end"] + 1e-6)
    clock, soles = times[active], heights[active]
    air = soles.min(axis=1) > .011
    spans = np.flatnonzero(np.diff(np.r_[False, air, False])).reshape(-1, 2)
    duration = max((clock[b - 1] - clock[a] for a, b in spans), default=0.)
    error = float(abs(soles[-1] - .001).max())
    return {"two_boot_landing": bool(duration and not air[0] and error <= .005),
            "airborne_s": float(duration), "end_sole_clearance_error_m": error}


def run(args):
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    if bool(args.prop) != bool(args.socket):
        raise ValueError("supply a prop and its socket together")
    start, end = args.movie_range or (0., args.duration)
    if args.movie_range and (not args.movie or args.quick_review or not 0 <= start < end <= args.duration):
        raise ValueError("--movie-range requires a valid movie interval")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from playback_events import playback_events

    schedule = json.loads(args.schedule)
    if args.quick_review:
        if args.out.exists():
            raise ValueError("use a new review folder")
        if args.cloth_collision:
            raise ValueError("run dense collision checks separately")
        if not args.dense:
            args.sample_fps = 16 if schedule else 4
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
        weapon is None or weapon.type != "MESH" or weapon.parent != arm
        or weapon.parent_type != "BONE" or weapon.parent_bone != args.socket
        or weapon.data.shape_keys or weapon.modifiers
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
    boot_heights = []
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
            # Gather all samples of one mesh together instead of looping over
            # every vertex at every frame of a dense independent replay.
            grouped = {}
            for on_sole, (mesh_id, vertex) in zip(sole, sites):
                grouped.setdefault(mesh_id, [[], []])[0].append(vertex)
                if on_sole:
                    grouped[mesh_id][1].append(vertex)
            foot_sites[name] = grouped
        contact_windows = [
            {**window, "positions": [], "heights": []} for window in windows
        ]
    floor = []
    stretch = []
    grips = []
    angles = []
    cloth = []
    cloth_collision = []
    body_faces = [_triangles(mesh) for mesh in meshes] if args.cloth_collision else []
    cape_faces = _triangles(cape) if cape else None
    cloth_initial = None
    grip_initial = None
    count = math.ceil(args.duration * args.sample_fps) + 1
    times = np.linspace(0, args.duration, count)
    extra = [t for p in schedule for t in (p["start"], p["end"], p["peak"], p.get("reach", p["peak"]))]
    extra.extend(t for w in contact_windows for t in (w["start_s"], w["end_s"]))
    if extra:
        times = np.unique(np.round(np.r_[times, extra], 8))
    roots, tips, arm_local, extents = [], [], [], []
    if weapon:
        tip = max(weapon.data.vertices, key=lambda v: v.co.length).co.copy()
        arm_joints = [arm.pose.bones.get(name + args.socket[-2:]) for name in ("upper_arm", "lower_arm")]
        weapon_points = np.array([tuple(v.co) for v in weapon.data.vertices])
        weapon_bounds = (weapon_points.min(axis=0), weapon_points.max(axis=0))
        weapon_tree = BVHTree.FromPolygons(weapon_points.tolist(), _triangles(weapon).tolist(), all_triangles=True)
        non_hand = [_outside_hand(mesh, args.socket) for mesh in meshes]
        weapon_floor, body_hits, cloth_hits = [], [], []
    for t in times:
        frame = t * 60
        scene.frame_set(int(frame), subframe=frame - int(frame))
        bpy.context.view_layer.update()
        root = np.array(arm.matrix_world @ arm.pose.bones[args.root].head)
        coordinates = [evaluated(o) for o in meshes]
        roots.append(root)
        if args.quick_review or args.render_frames:
            bounds = coordinates + [evaluated(o) for o in (weapon, cape) if o]
            origin = root * np.array([1, 1, 0])
            extents.append((np.min([p.min(axis=0) for p in bounds], axis=0) - origin,
                            np.max([p.max(axis=0) for p in bounds], axis=0) - origin))
        observed = {}
        for name, groups in foot_sites.items():
            low = min(coordinates[m][vertices, 2].min() for m, (vertices, _) in groups.items())
            xy = np.concatenate([coordinates[m][sole, :2] for m, (_, sole) in groups.items()])
            observed[name] = xy.mean(axis=0), float(low)
        if len(observed) == 2:
            boot_heights.append([h for _, h in observed.values()])
        for window in contact_windows:
            if window["start_s"] - 1e-6 <= t <= window["end_s"] + 1e-6:
                xy, low = observed[window["foot"]]
                window["positions"].append(xy)
                window["heights"].append(low)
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
            tips.append(np.array(weapon.matrix_world @ tip))
            transform = np.array(weapon.matrix_world.inverted())
            weapon_floor.append(float((weapon_points @ np.array(weapon.matrix_world)[2, :3]).min()
                                      + weapon.matrix_world.translation.z))
            body_hits.append(sum(_overlaps(weapon_tree, weapon_bounds, transform, p, f)
                                 for p, f in zip(coordinates, non_hand)))
            if all(arm_joints):
                arm_local.append([tuple(b.matrix_basis.to_quaternion()) for b in arm_joints])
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
            if weapon:
                cloth_hits.append(_overlaps(weapon_tree, weapon_bounds, transform, posed_cape, cape_faces))
            # Root rotation can make a frozen cape look animated. Compare
            # only the evaluated mesh in its own frame, preserving metre scale.
            rotation = cape.matrix_world.to_quaternion().to_matrix()
            points = (posed_cape - np.array(cape.matrix_world.translation)) @ np.array(rotation)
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
        "clip": args.clip, "prop": args.prop, "socket": args.socket, "cloth": args.cloth,
        "samples": len(times),
        "sample_fps": args.sample_fps,
        "bones": len(arm.data.bones),
        "duration_s": args.duration,
        "max_body_floor_penetration_m": max(0.0, -min(floor)),
        "min_body_surface_m": min(floor),
        "worst_body_edge_stretch_p99": max(stretch),
        "max_grip_drift_m": max(grips, default=None),
        "max_grip_angle_deg": max(angles, default=None),
        "max_cloth_displacement_m": max(cloth, default=None),
    }
    frames, readings, blockers = playback_events(times, schedule, floor, roots, stretch, tips, arm_local, args.socket)
    for phase, row in zip(schedule, readings):
        if phase["action"] == "jump" and args.contacts:
            if not boot_heights:
                blockers.append(f"{phase['id']} missing two boot surfaces")
                continue
            row.update(boot_flight(times, np.asarray(boot_heights), phase))
            if not row["two_boot_landing"] or row["airborne_s"] + 2 / args.sample_fps < .2 / phase.get("rate", 1):
                blockers.append(f"{phase['id']} missing two-foot flight and landing")
    if weapon:
        report["min_weapon_floor_margin_m"] = min(weapon_floor)
        if min(weapon_floor) < -.002:
            blockers.append("weapon below floor")
        for surface, hits in (("body", body_hits), ("cloth", cloth_hits)):
            if not hits:
                continue
            report[f"weapon_{surface}_collision"] = {
                "samples": len(hits), "frames_with_triangle_overlap": int(np.count_nonzero(hits)),
                "max_overlapping_triangle_pairs": max(hits),
                "first_overlap_s": float(times[np.flatnonzero(hits)[0]]) if any(hits) else None,
            }
            if any(hits):
                blockers.append(f"weapon intersects {surface}")
    if cape and max(cloth) <= .001 and (not schedule or any(p["action"] != "wait" for p in schedule)):
        blockers.append("no local cloth deformation")
    report.update(phases=readings, blockers=blockers, visual_approval=False,
                  worst_sampled_strain_time_s=float(times[np.argmax(stretch)]))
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
        snapshots = [(item["view"], item["seconds"]) for item in frames]
        report.update(review="dense playback" if args.dense else "sparse diagnostic only", frames=frames)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "playback.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report), flush=True)
    if args.render_frames <= 0 and not args.quick_review:
        return
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 6 if args.quick_review or args.movie else 12
    if args.movie:
        scene.render.use_persistent_data = True
        scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 672 * args.movie_scale if args.movie else 480
    scene.render.resolution_y = 540 * args.movie_scale if args.movie else 540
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
    light.data.energy = 690
    light.data.size = 3
    bpy.ops.object.light_add(type="AREA")
    rim = bpy.context.object
    rim.data.energy = 480
    rim.data.size = 2
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, -0.002))
    floor_obj = bpy.context.object
    material = bpy.data.materials.new("Floor")
    material.diffuse_color = (0.07, 0.09, 0.12, 1)
    if args.movie:
        # A world-fixed half-metre pattern makes sliding and travel visible
        # while the camera tracks the root horizontally.
        material.use_nodes = True
        nodes, links = material.node_tree.nodes, material.node_tree.links
        tile = nodes.new("ShaderNodeTexChecker")
        tile.inputs["Color1"].default_value = (.065, .084, .11, 1)
        tile.inputs["Color2"].default_value = (.087, .11, .145, 1)
        tile.inputs["Scale"].default_value = 2.
        links.new(nodes.new("ShaderNodeTexCoord").outputs["Object"], tile.inputs["Vector"])
        links.new(tile.outputs["Color"], nodes.get("Principled BSDF").inputs["Base Color"])
    floor_obj.data.materials.append(material)
    offsets = camera_offsets(args.socket)
    aspect = scene.render.resolution_x / scene.render.resolution_y
    # Track horizontal root travel only. Fit one camera per angle over the
    # entire clip, including airborne frames and equipment, to avoid pumping.
    def framing(view, limits):
        orientation = (-Vector(offsets[view])).to_track_quat("-Z", "Y")
        basis = np.array(orientation.to_matrix())[:, :2]
        lo, hi = limits[:, 0], limits[:, 1]
        middle = (lo + hi) * .5 @ basis
        radius = (hi - lo) * .5 @ abs(basis)
        low = (middle - radius).min(axis=0)
        high = (middle + radius).max(axis=0)
        centre = basis @ ((low + high) * .5)
        width, height = high - low
        scale = max(width, height * aspect) * max(1, 1 / aspect) * 1.10
        return Vector(centre), scale

    extents = np.asarray(extents)
    if not args.quick_review:
        snapshots = [(args.view, t) for t in np.linspace(start, end, args.render_frames, endpoint=not args.movie)]
    for index, (view, t) in enumerate(snapshots):
        frame = t * 60
        scene.frame_set(int(frame), subframe=frame - int(frame))
        root = arm.matrix_world @ arm.pose.bones[args.root].head
        centre = Vector((root.x, root.y, args.camera_height))
        camera.data.ortho_scale = args.camera_scale
        if args.quick_review or (args.movie and not args.lock_camera):
            limits = extents[[np.argmin(abs(times - t))]] if args.quick_review else extents
            shift, camera.data.ortho_scale = framing(view, limits)
            centre = Vector((root.x, root.y, 0)) + shift
        if view == "grip":
            centre = weapon.matrix_world.translation
            camera.data.ortho_scale = args.camera_scale * 0.18
        camera.location = centre + Vector(offsets[view])
        camera.rotation_euler = (
            (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
        )
        focus = Vector((root.x, root.y, 1))
        rim.location = focus + Vector((2.5, 2.5, 2.8))
        rim.rotation_euler = (focus - rim.location).to_track_quat("-Z", "Y").to_euler()
        light.location = focus + Vector((-2, -3, 4))
        light.rotation_euler = (
            (focus - light.location).to_track_quat("-Z", "Y").to_euler()
        )
        if args.movie and weapon:
            from bpy_extras.object_utils import world_to_camera_view
            bpy.context.view_layer.update()
            uv = world_to_camera_view(scene, camera, weapon.matrix_world @ tip)
            report.setdefault("tip_pixels", []).append([
                float(uv.x * scene.render.resolution_x), float((1 - uv.y) * scene.render.resolution_y)
            ])
        name = report["frames"][index]["file"] if args.quick_review else f"pose-{index:03d}.png"
        scene.render.filepath = str((args.out / name).resolve())
        bpy.ops.render.render(write_still=True)
    if args.movie:
        report.update(view=args.view, render_fps=args.render_frames / (end-start), movie_range=[start, end],
                      ortho_scale=camera.data.ortho_scale, lock_camera=args.lock_camera)
        (args.out / "playback.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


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
                        help="render measured action events plus back, worst strain and grip")
    parser.add_argument("--schedule", default="[]")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--movie", action="store_true", help="fit a fixed camera and exclude the final endpoint")
    parser.add_argument("--movie-range", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument("--movie-scale", type=int, choices=(1, 2), default=1)
    parser.add_argument("--camera-scale", type=float, default=2.65)
    parser.add_argument("--lock-camera", action="store_true", help="use identical framing across movie takes")
    parser.add_argument("--camera-height", type=float, default=1.0)
    parser.add_argument("--view", choices=("front", "side", "back", "oblique"), default="front")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args(sys.argv[sys.argv.index("--") + 1 :]))
