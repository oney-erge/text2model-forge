"""Reimport a six-revision kit example with Blender and sample the entire performance.

blender -b --factory-startup --python-exit-code 1 --python scripts/check_armour_blender.py -- KIT REPORT
"""

import hashlib
import json
import sys
from pathlib import Path

import bpy
from mathutils.bvhtree import BVHTree


def tree(obj):
    return BVHTree.FromPolygons(
        [obj.matrix_world @ v.co for v in obj.data.vertices],
        [tuple(p.vertices) for p in obj.data.polygons],
        all_triangles=True,
    )


def verify(folder, i):
    glb = folder / f"{i}.glb"
    report = json.loads((folder / f"{i}.report.json").read_text(encoding="utf-8-sig"))
    digest = hashlib.sha256(glb.read_bytes()).hexdigest()
    assert digest == report["source_sha256"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 60
    bpy.ops.import_scene.gltf(filepath=str(glb))
    objects = bpy.data.objects
    body = objects["body"]
    head = objects["head"]
    eyes = [objects[k + "_eye"] for k in ("left", "right")]
    feet = [objects["foot_" + k] for k in ("right", "left")]
    hand, weapon = objects["hand_right"], objects["weapon"]
    assert weapon.parent == hand and objects["shield"].parent == objects["forearm_left"]
    assert all(e.parent == head for e in eyes)
    cloth = bpy.data.materials["cloth"]
    bsdf = next(n for n in cloth.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    rgb = list(bsdf.inputs["Base Color"].default_value)[:3]
    assert (rgb[2] > rgb[0]) == (i == 0)
    interval = report["intervals"][0]
    walk = round(interval["end_s"] * 60)
    end = round(report["intervals"][-1]["end_s"] * 60)
    assert (walk, end) == (
        (120, 120) if i < 3 else (160, 160) if i == 3 else (160, 220)
    )
    assert max(round(action.frame_range[1]) for action in bpy.data.actions) == end
    sole = [min(v.co.z for v in foot.data.vertices) for foot in feet]
    guard = weapon.matrix_world.inverted() @ hand.matrix_world
    offsets = [head.matrix_world.inverted() @ e.matrix_world for e in eyes]
    max_slip = max_plant = max_grip = max_scale = max_eye = max_air = penetration = 0.0
    root_z, path, hits = [], [], {}
    cape = objects["cape"]
    deps = bpy.context.evaluated_depsgraph_get()
    edges = [tuple(e.vertices) for e in cape.data.edges]
    rest = cape.data.vertices
    lengths = [(rest[a].co - rest[b].co).length for a, b in edges]
    max_stretch = 0.0
    for frame in range(end + 1):
        scene.frame_set(frame)
        matrix = weapon.matrix_world.inverted() @ hand.matrix_world
        max_grip = max(
            max_grip,
            max(abs(v) for row in matrix - guard for v in row),
            (hand.matrix_world.translation - weapon.matrix_world.translation).length,
        )
        for eye, ref in zip(eyes, offsets):
            check = head.matrix_world.inverted() @ eye.matrix_world
            max_eye = max(max_eye, max(abs(v) for row in check - ref for v in row))
        for item in (weapon, objects["shield"]):
            matrix = item.matrix_world.to_3x3()
            max_scale = max(
                max_scale,
                abs(matrix.determinant() - 1),
                max(abs(s - 1) for s in matrix.to_scale()),
            )
        xyz = [f.matrix_world.translation for f in feet]
        h = [pos.z + dz for pos, dz in zip(xyz, sole)]
        penetration = max(penetration, -min(h))
        root_z.append(-body.matrix_world.translation.y)
        path.append(
            [
                *body.matrix_world.translation,
                *hand.matrix_world.translation,
                *xyz[0],
                *xyz[1],
                *head.matrix_world.translation,
            ]
        )
        if frame <= walk:
            step = min(3, frame * 4 // walk)
            stance = 1 - step % 2
            planted = xyz[stance]
            max_slip = max(max_slip, abs(-planted.y - step * 0.30))
            max_plant = max(max_plant, abs(h[stance]))
        else:
            max_air = max(max_air, min(h))
        vertices = cape.evaluated_get(deps).data.vertices
        max_stretch = max(
            max_stretch,
            max(
                (vertices[a].co - vertices[b].co).length / length
                for (a, b), length in zip(edges, lengths)
            ),
        )
        # Exclude intended hand contact. The check covers these ten body/gear pairs only.
        for tool, others in (
            (
                "weapon",
                [
                    "head",
                    "body",
                    "arm_right",
                    "forearm_right",
                    "thigh_right",
                    "shin_right",
                ],
            ),
            ("shield", ["body", "head", "shin_left", "thigh_left"]),
        ):
            held = tree(objects[tool])
            for other in others:
                mesh = objects[other]
                if mesh.type == "ARMATURE":
                    mesh = next(
                        c
                        for c in mesh.children
                        if c.type == "MESH" and c.name.startswith(other + ".")
                    )
                if held.overlap(tree(mesh)):
                    hits.setdefault(tool + "/" + other, []).append(frame)
    assert abs(root_z[0]) < 1e-5 and abs(root_z[-1] - 0.9) < 1e-4
    assert max(max_grip, max_scale, max_eye, max_slip, max_plant, penetration) < 1e-4
    assert max_air > 0.35 if i >= 4 else max_air == 0
    assert max(abs(v) for v in h) < 1e-4
    return {
        "revision": report["revision"],
        "glb_sha256": digest,
        "samples": len(path),
        "cape_linear_rgb": rgb,
        "distance_m": root_z[-1],
        "speed_m_s": root_z[walk] * 60 / walk,
        "air_clearance_m": max_air,
        "planted_slip_m": max_slip,
        "ground_error_m": max(max_plant, penetration),
        "grip_matrix_error": max_grip,
        "max_cape_edge_ratio": max_stretch,
        "rigid_scale_error": max_scale,
        "eye_matrix_error": max_eye,
        "sampled_surface_intersections": hits,
    }, path


def main(folder, destination):
    reports, paths = zip(*(verify(folder, i) for i in range(6)))
    for a, b in ((0, 1), (1, 2), (3, 4), (4, 5)):
        assert (
            max(abs(x - y) for m, n in zip(paths[a], paths[b]) for x, y in zip(m, n))
            < 1e-5
        )
    # 120 and 160 intervals meet every third and fourth frame, respectively.
    assert (
        max(
            abs(x - y)
            for m, n in zip(paths[2][::3], paths[3][::4])
            for x, y in zip(m, n)
        )
        < 1e-5
    )
    result = {
        "blender": bpy.app.version_string,
        "fps": 60,
        "versions": reports,
        "shared_pose_error_below": 1e-5,
        "scope": "Root, grip, head and ankle traces at 60 Hz. Selected rigid surface intersections at 60 Hz.",
    }
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    assert all(
        not r["sampled_surface_intersections"] and r["max_cape_edge_ratio"] < 1.1
        for r in reports
    ), "inspect collision and cape metrics"
    print("Reimported all six GLBs", sum(r["samples"] for r in reports))


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[sys.argv.index("--") + 1 :]))
