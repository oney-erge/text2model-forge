"""Make light meshes with baked pictures out of a heavy one that `asset_language/models.py` hands over. Processor only.

    blender --background --factory-startup --python build_program_models.py -- WORK_FOLDER

WORK_FOLDER/job.json says how many triangles and pixels each level gets. The mesh comes as `mesh.npz`: `points`, the corners of every triangle in `faces`, their
place on the picture in `uv` and the material of each triangle in `materials`. Each level goes back in the same form with
the `normals` of its corners. Texture coordinates count from the lower left, as Blender has it.
"""

import json
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

AXES = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)


def build(name, data):
    """A mesh object in the scene, all of it smooth."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([], [], [])
    points, faces = data["points"], data["faces"]
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set("material_index", data["materials"].astype(np.int32))
    mesh.update(calc_edges=True)
    layer = mesh.uv_layers.new(name="uv")
    layer.data.foreach_set("uv", data["uv"].astype(np.float32).ravel())
    # Cloth as thin as a grid cell has both its sides on the same three points. Blender counts such a triangle twice and, when it takes some
    # away, tears the mesh: of 12,863 that were asked for 3,171 were left, all of them holes and folds.
    mesh.validate()
    mesh.shade_smooth()
    thing = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(thing)
    return thing


def choose(*things):
    for other in bpy.context.selected_objects:
        other.select_set(False)
    for thing in things:
        thing.select_set(True)
    bpy.context.view_layer.objects.active = things[-1]


def lighter(heavy, faces, crumb):
    """A copy with at most this many triangles."""
    low = heavy.copy()
    low.data = heavy.data.copy()
    bpy.context.collection.objects.link(low)
    choose(low)
    if faces < len(low.data.polygons):
        shrink = low.modifiers.new("lighter", "DECIMATE")
        shrink.ratio, shrink.use_collapse_triangulate = faces / len(low.data.polygons), True
        bpy.ops.object.modifier_apply(modifier="lighter")
    # A triangle without a surface has no direction and no place on the picture.
    work = bmesh.new()
    work.from_mesh(low.data)
    bmesh.ops.dissolve_degenerate(work, edges=work.edges, dist=1e-6)
    bmesh.ops.triangulate(work, faces=[f for f in work.faces if len(f.verts) > 3])
    bmesh.ops.delete(work, geom=[f for f in work.faces if f.calc_area() < 1e-12], context="FACES")
    # Something thin falls flat into two triangles back to back, which hold nothing between them.
    twins = {}
    for face in work.faces:
        twins.setdefault(frozenset(face.verts), []).append(face)
    bmesh.ops.delete(work, geom=[f for pair in twins.values() if len(pair) > 1 for f in pair], context="FACES")
    left, whole = set(work.faces), sum(f.calc_area() for f in work.faces)
    while left:
        lump = [left.pop()]
        for face in lump:
            for edge in face.edges:
                for other in edge.link_faces:
                    if other in left:
                        left.remove(other)
                        lump.append(other)
        # A loose chip of the source is a dot here, and would only cost its margin on the picture.
        if sum(f.calc_area() for f in lump) < crumb * whole:
            bmesh.ops.delete(work, geom=lump, context="FACES")
    bmesh.ops.delete(work, geom=[v for v in work.verts if not v.link_faces], context="VERTS")
    work.to_mesh(low.data)
    work.free()
    low.data.shade_smooth()
    return low


def charts(low, smooth, small):
    """Cut the mesh where it turns from one of the six sides to another, and mark those edges. Returns the piece of every triangle."""
    mesh = low.data
    count = len(mesh.polygons)
    normals, areas = np.empty(count * 3), np.empty(count)
    mesh.polygons.foreach_get("normal", normals)
    mesh.polygons.foreach_get("area", areas)
    normals = normals.reshape(-1, 3)
    corners = np.empty(count * 3, int)
    mesh.loops.foreach_get("edge_index", corners)
    order = np.argsort(corners, kind="stable")
    edge, face = corners[order], order // 3
    # Edges with two triangles. The others are the rim of a sheet, or a fold where three meet, which is always cut.
    starts, counts = np.unique(edge, return_index=True, return_counts=True)[1:]
    pairs = np.stack([face[starts[counts == 2]], face[starts[counts == 2] + 1]], axis=1)
    lines = edge[starts[counts == 2]]
    ends = np.empty(len(mesh.edges) * 2, int)
    mesh.edges.foreach_get("vertices", ends)
    points = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", points)
    ends, points = ends.reshape(-1, 2), points.reshape(-1, 3)
    long = np.linalg.norm(points[ends[lines, 0]] - points[ends[lines, 1]], axis=1)
    # Every wrinkle has six sides of its own. Only the broad shape says where a piece should end.
    broad = normals * areas[:, None]
    for _ in range(smooth):
        spread = broad.copy()
        np.add.at(spread, pairs[:, 0], broad[pairs[:, 1]])
        np.add.at(spread, pairs[:, 1], broad[pairs[:, 0]])
        broad = spread / 4
    side = (broad @ AXES.T).argmax(axis=1)

    root = list(range(count))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for a, b in pairs[side[pairs[:, 0]] == side[pairs[:, 1]]].tolist():
        a, b = find(a), find(b)
        if a != b:
            root[a] = b
    piece = np.unique([find(i) for i in range(count)], return_inverse=True)[1]
    # A piece too small to be worth its margin joins the neighbour it shares most of its rim with, the smallest first.
    least = small * areas.sum()
    for _ in range(12):
        size = np.bincount(piece, areas)
        a, b = piece[pairs[:, 0]], piece[pairs[:, 1]]
        apart = a != b
        if not (size < least).any() or not apart.any():
            break
        rim = {}
        for i, j, length in zip(a[apart].tolist(), b[apart].tolist(), long[apart].tolist()):
            for one, other in ((i, j), (j, i)):
                if size[one] < least:
                    beside = rim.setdefault(one, {})
                    beside[other] = beside.get(other, 0.0) + length
        if not rim:
            break
        into, moved = np.arange(len(size)), set()
        for one in sorted(rim, key=lambda i: size[i]):
            other = max(rim[one], key=rim[one].get)
            # Two that would join each other in one round only move once.
            if one not in moved and other not in moved:
                into[one] = other
                moved |= {one, other}
        piece = np.unique(into[piece], return_inverse=True)[1]
    cut = np.ones(len(mesh.edges), bool)
    cut[lines] = piece[pairs[:, 0]] != piece[pairs[:, 1]]
    opened(piece, pairs, lines, ends, cut)
    mesh.edges.foreach_set("use_seam", cut)
    return piece


def opened(piece, pairs, lines, ends, cut):
    """Cut every ring and tube open. A piece can only be laid flat in one part if it has one rim.

    Walk over a piece from triangle to triangle. The edges that were not needed to reach all of them hang together, and what is
    left of them without their loose ends joins every rim of the piece with the others.

    A rim needs three corners. A closed lump has none, or two if it hangs on the rest by an edge. Blender lays such a piece out
    without an end, and every other piece shrinks to a dot beside it. So there all the edges that were not needed are cut."""
    beside, reached = [[] for _ in piece], np.zeros(len(piece), bool)
    inner = np.flatnonzero(~cut[lines])
    for k in inner.tolist():
        a, b = pairs[k].tolist()
        beside[a].append((b, k))
        beside[b].append((a, k))
    walked = np.zeros(len(lines), bool)
    for first in range(len(piece)):
        if reached[first]:
            continue
        reached[first], row = True, [first]
        for face in row:
            for other, k in beside[face]:
                if not reached[other]:
                    reached[other] = walked[k] = True
                    row.append(other)
    loose = {int(k) for k in inner if not walked[k]}
    # Pieces share corners, so an end is counted for each of them on its own.
    at, rim = {}, set()
    for k in loose:
        for end in ends[lines[k]].tolist():
            at.setdefault((int(piece[pairs[k, 0]]), end), set()).add(k)
    for k in np.flatnonzero(cut[lines]).tolist():
        for end in ends[lines[k]].tolist():
            rim |= {(int(piece[pairs[k, 0]]), end), (int(piece[pairs[k, 1]]), end)}
    whole = set(lines.tolist())
    odd = {end for edge in range(len(ends)) if edge not in whole for end in ends[edge].tolist()}
    corners = np.bincount([part for part, _ in rim | {spot for spot in at if spot[1] in odd}], minlength=piece.max() + 1)
    tips = [spot for spot, edges in at.items() if len(edges) == 1 and spot not in rim and spot[1] not in odd and corners[spot[0]] > 2]
    while tips:
        spot = tips.pop()
        if len(at[spot]) != 1:
            continue
        k = at[spot].pop()
        loose.discard(k)
        for end in ends[lines[k]].tolist():
            other = spot[0], end
            at[other].discard(k)
            if len(at[other]) == 1 and other not in rim and end not in odd:
                tips.append(other)
    cut[lines[sorted(loose)]] = True


def unwrap(low, side, settings):
    """Lay the pieces flat beside each other on one picture, all of them at one scale."""
    mesh = low.data
    piece = charts(low, settings["charts_smooth"], settings["small_chart"])
    choose(low)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    # The other methods keep angles and let a sleeve grow to ten times the size of the face beside it.
    bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", iterations=settings["unwrap_steps"], fill_holes=True, no_flip=True, correct_aspect=False, margin=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    count, layer = len(mesh.polygons), mesh.uv_layers.active.data
    flat, points, faces = np.empty(count * 6, np.float32), np.empty(len(mesh.vertices) * 3, np.float32), np.empty(count * 3, np.int32)
    layer.foreach_get("uv", flat)
    mesh.vertices.foreach_get("co", points)
    mesh.loops.foreach_get("vertex_index", faces)
    flat, solid = flat.reshape(-1, 3, 2).astype(float), points.reshape(-1, 3)[faces.reshape(-1, 3)].astype(float)
    across = np.cross(solid[:, 1] - solid[:, 0], solid[:, 2] - solid[:, 0])
    areas = np.linalg.norm(across, axis=1) / 2
    order, seen = np.argsort(piece, kind="stable"), 0
    for mine in np.split(order, np.flatnonzero(np.diff(piece[order])) + 1):
        spots, own = flat[mine], areas[mine]
        one, two = spots[:, 1] - spots[:, 0], spots[:, 2] - spots[:, 0]
        laid = (one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]) / 2
        whole = laid.sum()
        grown = laid / np.maximum(own, 1e-12) * own.sum() / max(whole, 1e-12)
        # Some pieces cannot be evened out and shrink to a line or shoot across the picture. Seen from in front they are at least whole.
        if not np.isfinite(spots).all() or whole <= 1e-12 or own[(grown < 0.2) | (grown > 5)].sum() > 0.1 * own.sum():
            towards = across[mine].sum(axis=0)
            towards = towards / max(np.linalg.norm(towards), 1e-12) if np.linalg.norm(towards) > 1e-12 else np.array([0.0, 0.0, 1.0])
            right = np.cross(np.eye(3)[np.abs(towards).argmin()], towards)
            right /= np.linalg.norm(right)
            seen += 1
            flat[mine] = np.stack([solid[mine] @ right, solid[mine] @ np.cross(towards, right)], axis=-1)
        else:
            flat[mine] = spots * np.sqrt(own.sum() / whole)
    # No two pieces touch, so the packing knows them apart.
    low_, high = np.array([(flat[piece == p].min(axis=(0, 1)), flat[piece == p].max(axis=(0, 1))) for p in range(piece.max() + 1)]).transpose(1, 0, 2)
    starts = np.concatenate([[0], np.cumsum((high - low_)[:, 0] + 0.01 * np.ptp(solid.reshape(-1, 3), axis=0).max())[:-1]])
    flat += (np.stack([starts, np.zeros(len(starts))], axis=1) - low_)[piece][:, None]
    layer.foreach_set("uv", flat.astype(np.float32).ravel())
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    # The pieces are in metres and come to fill about half of the picture, which says how wide the margin has to be. Letting
    # Blender search for it takes ten times as long.
    margin = settings["margin_pixels"] / side * float(np.sqrt(2 * areas.sum()))
    bpy.ops.uv.pack_islands(rotate=True, rotate_method="CARDINAL", scale=True, margin_method="ADD", margin=margin, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh.update()
    return {"pieces": int(piece.max()) + 1, "seen_from_in_front": seen}


def away(low, heavy):
    """How far the light mesh is from the heavy one, in the worst places but not the very worst."""
    tree = BVHTree.FromObject(heavy, bpy.context.evaluated_depsgraph_get())
    points = [p.center for p in low.data.polygons]
    return float(np.quantile([tree.find_nearest(p)[3] or 0.0 for p in points], 0.998))


def bake(heavy, low, level, sources, folder, settings):
    """Look from the light mesh at the heavy one, once for every picture."""
    scene, side = bpy.context.scene, level["texture"]
    shown = bpy.data.materials.new("shown")
    shown.use_nodes = True
    tree = shown.node_tree
    tree.nodes.clear()
    light, out, image = (tree.nodes.new(kind) for kind in ("ShaderNodeEmission", "ShaderNodeOutputMaterial", "ShaderNodeTexImage"))
    tree.links.new(image.outputs["Color"], light.inputs["Color"])
    tree.links.new(light.outputs["Emission"], out.inputs["Surface"])
    heavy.data.materials.clear()
    heavy.data.materials.append(shown)
    target = bpy.data.materials.new("target")
    target.use_nodes = True
    onto = target.node_tree.nodes.new("ShaderNodeTexImage")
    target.node_tree.nodes.active = onto
    low.data.materials.clear()
    low.data.materials.append(target)
    reach = max(1.5 * away(low, heavy), 0.002 * max(heavy.dimensions))
    how = scene.render.bake
    how.use_selected_to_active, how.cage_extrusion, how.max_ray_distance = True, reach, 2.5 * reach
    how.margin, how.margin_type = settings["margin_pixels"], "EXTEND"
    how.normal_space, how.normal_r, how.normal_g, how.normal_b = "TANGENT", "POS_X", "POS_Y", "POS_Z"
    made = {}
    for role, kind, source in (*((role, "EMIT", source) for role, source in sources.items()), ("normal", "NORMAL", sources["color"])):
        image.image = bpy.data.images.load(source, check_existing=True)
        # Gloss and relief are numbers, not colors.
        image.image.colorspace_settings.name = "Non-Color" if role == "gloss" else "sRGB"
        picture = bpy.data.images.new(role, side, side, alpha=False)
        if role in ("normal", "gloss"):
            picture.colorspace_settings.name = "Non-Color"
        onto.image = picture
        choose(heavy, low)
        scene.cycles.samples = settings["samples"]
        bpy.ops.object.bake(type=kind)
        made[role] = f"{level['name']}_{role}.png"
        picture.filepath_raw, picture.file_format = str(folder / made[role]), "PNG"
        picture.save()
        bpy.data.images.remove(picture)
    return made, reach


def corners(low):
    """The mesh as arrays, one entry for every corner of every triangle."""
    mesh = low.data
    count = len(mesh.polygons)
    points, faces, uv, normals, materials = np.empty(len(mesh.vertices) * 3, np.float32), np.empty(count * 3, np.int32), np.empty(count * 6, np.float32), np.empty(count * 9, np.float32), np.empty(count, np.int32)
    mesh.vertices.foreach_get("co", points)
    mesh.loops.foreach_get("vertex_index", faces)
    mesh.uv_layers.active.data.foreach_get("uv", uv)
    mesh.corner_normals.foreach_get("vector", normals)
    mesh.polygons.foreach_get("material_index", materials)
    return {"points": points.reshape(-1, 3), "faces": faces.reshape(-1, 3), "uv": uv.reshape(-1, 3, 2), "normals": normals.reshape(-1, 3, 3), "materials": materials}


def main():
    folder = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    settings, made = job["settings"], []
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.device = "CPU"
    with np.load(folder / "mesh.npz") as data:
        heavy = build(job["name"], data)
    for level in job["levels"]:
        low = lighter(heavy, level["faces"], settings["crumb"])
        entry = {"name": level["name"]}
        if job.get("color"):
            entry |= unwrap(low, level["texture"], settings)
            pictures, reach = bake(heavy, low, level, {role: str(folder / job[role]) for role in ("color", "gloss", "glow") if job.get(role)}, folder, settings)
            entry |= {"pictures": pictures, "reach": reach}
        arrays = corners(low)
        np.savez(folder / f"{level['name']}.npz", **arrays)
        made.append({**entry, "triangles": len(arrays["faces"])})
        bpy.data.objects.remove(low)
    (folder / "made.json").write_text(json.dumps({"blender": bpy.app.version_string, "levels": made}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
