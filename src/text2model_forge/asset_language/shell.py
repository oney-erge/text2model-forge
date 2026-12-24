"""Inspect the rear head surface and line small openings in a declared closed shell."""

from __future__ import annotations

import hashlib

import numpy as np

from ..articulation.motion import rest_world
from .appearance_audit import _first_hit, _sample, _texture
from .cape_collision import _body_triangles
from .rig_import import BASIS
from .texture_regions import _array
from .timing import _pack_glb, _unpack_glb


def openings(mask):
    """Find enclosed voids only. Ignore open contours and subpixel noise."""
    from collections import deque

    empty = ~np.pad(mask.astype(bool), 1)
    for y, x in zip(*np.nonzero(empty)):
        if not empty[y, x]:
            continue
        pending = deque([(y, x)])
        empty[y, x] = False
        points = []
        while pending:
            row, col = pending.popleft()
            points.append((row-1, col-1))
            for i, j in ((row-1, col), (row+1, col), (row, col-1), (row, col+1)):
                if 0 <= i < empty.shape[0] and 0 <= j < empty.shape[1] and empty[i, j]:
                    pending.append((i, j))
                    empty[i, j] = False
        if (y, x) != (0, 0) and len(points) >= 12:
            yield np.asarray(points)


def _rear(vertices, faces, center, step):
    # Isolate the shell behind the head joint. Do not project the face into it.
    pixels = (vertices[:, [0, 2]] - center[[0, 2]]) / step + 128
    region = (pixels[faces].max(axis=1) >= 0).all(axis=1) & (pixels[faces].min(axis=1) < 257).all(axis=1)
    selected = np.flatnonzero(region)
    depth, ids, bary = _first_hit(pixels, vertices[:, 1], faces[selected], (257, 257))
    if not len(selected):
        raise ValueError("no geometry near the head joint")
    return depth, selected[ids], bary


def _panel(hole, depth, center, step, points):
    """Form one reinforcing band along the back of a closed helmet.

    Estimate the outer radius above and below the openings from the actual
    head. Tuck the ends and both long edges into the intact plate.
    """
    lo, hi = hole.min(axis=0), hole.max(axis=0)
    if hi[0]-lo[0] > 28 or min(lo) < 12 or max(hi) > 244:
        raise ValueError("unresolved rear shell opening, check the reconstruction")
    yy, xx = np.indices(depth.shape)
    rim = ((yy >= lo[0]-12) & (yy <= hi[0]+12) & (xx >= lo[1]-5) & (xx <= hi[1]+5)
           & (depth > center[1]+15*step))
    if rim.sum() < 80:
        raise ValueError("insufficient intact rear surface for a closed shell")
    mid = center[2] + ((lo[0]+hi[0])*.5-128)*step
    half = ((hi[0]-lo[0])*.5+7)*step
    x, y, _ = (points[:, :3] - center).T
    dz = points[:, 2] - mid
    region = (abs(dz) < half+12*step) & (y > 0)
    radial = np.hypot(x[region], y[region])
    theta = np.arctan2(x[region], y[region])
    dz = dz[region]
    phi = np.linspace(-1.38, 1.38, 111)
    distance = abs(phi[:, None] - theta[None, :])
    banks = []
    for side in (-1, 1):
        valid = (distance < .09) & (side*dz[None, :] > half - 2*step)
        if np.any(valid.sum(axis=1) < 2):
            raise ValueError("missing support at sides of closed shell")
        radii = np.where(valid, radial, 0).max(axis=1)
        kernel = np.exp(-.5*(np.arange(-6, 7)/2)**2)
        banks.append(np.convolve(np.pad(radii, 6, mode="edge"), kernel/kernel.sum(), "valid"))
    bottom, top = banks
    h = np.array([-1., -.91, -.81, -.69, -.6, 0., .6, .69, .81, .91, 1.])[:, None]
    bevel = np.array([-9., .8, 3., 3.5, 2.7, 3., 2.7, 3.5, 3., .8, -9.])[:, None]
    radius = bottom + (top - bottom) * (.5 + .5*h) + step * bevel
    radius -= np.clip((abs(phi) - 1.12) / .26, 0, 1)**2 * 15*step
    grid = np.stack((center[0] + radius*np.sin(phi), center[1]+radius*np.cos(phi),
                     np.broadcast_to(mid+h*half, radius.shape)), axis=-1)
    along, across = np.gradient(grid, axis=(0, 1))
    normals = np.cross(along, across).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    rows, cols = radius.shape
    cells = np.arange(rows*cols).reshape(rows, cols)[:-1, :-1].ravel()
    triangles = cells[:, None] + [0, cols, 1, 1, cols, cols+1]
    return grid.reshape(-1, 3), normals, triangles.reshape(-1, 3), np.where(rim)


def _sides(points, faces, rig, step):
    """Project both flanks without the arms, in the fitted spine frame."""
    joints = {j.joint_id: m[:3, 3] for j, m in zip(rig.joints, rest_world(rig))}
    center = joints["spine_02"]
    span = np.linalg.norm(joints["upper_arm_l"] - joints["upper_arm_r"])
    if not 100*step < span < 650*step:
        raise ValueError("cannot establish the shoulder span for a closed torso")
    region = (abs(points[:, 0]-center[0]) < .56*span)
    region &= (points[:, 2] > joints["spine_01"][2]) & (points[:, 2] < joints["chest"][2])
    selected = np.flatnonzero(region[faces].all(axis=1))
    if not len(selected):
        raise ValueError("missing torso for side inspection")
    pixels = (points[:, 1:3] - center[1:3]) / step + 200
    for side in (-1, 1):
        depth, ids, bary = _first_hit(pixels, (points[:, 0]-center[0])*side, faces[selected], (401, 401))
        # A recess remains on this side of the spine. A hole exposes the
        # opposite wall or empty space. Ignore isolated sub-centimetre details.
        holes = [h for h in openings(depth > 0) if len(h) > 160]
        yield side, center, depth, selected[ids], bary, holes


def _flank(hole, depth, center, side, step):
    lo, hi = hole.min(axis=0), hole.max(axis=0)
    if max(hi-lo) > 110 or min(lo) < 28 or max(hi) > 372:
        raise ValueError("large side opening requires a new surface")
    yy, xx = np.indices(depth.shape)
    rim = ((yy > lo[0]-19) & (yy < hi[0]+19) & (xx > lo[1]-19) & (xx < hi[1]+19)
           & (depth > 45*step))
    y, x = np.where(rim)
    mid = (lo + hi) * .5

    def terms(y, x):
        u, v = x - mid[1], y - mid[0]
        return np.column_stack((u*0+1, u, v, u*u, u*v, v*v))

    mat = terms(y, x)
    target = depth[y, x]
    keep = np.ones(len(mat), dtype=bool)
    for _ in range(4):
        if keep.sum() < 200:
            raise ValueError("insufficient intact flank around the opening")
        coeff = np.linalg.lstsq(mat[keep], target[keep], rcond=None)[0]
        errors = np.abs(mat @ coeff - target)
        keep = errors <= max(2*step, 2.5*np.median(errors))
    if np.median(errors) > 6*step:
        raise ValueError("side contour too irregular to infer safely")
    grid = np.mgrid[lo[0]-24:hi[0]+25:3, lo[1]-24:hi[1]+25:3]
    rows, cols = grid.shape[1:]
    v, u = grid.reshape(2, -1)
    border = np.minimum.reduce([v-v.min(), v.max()-v, u-u.min(), u.max()-u])
    plate = terms(v, u) @ coeff + (3 - 18*np.clip(1-border/17, 0, 1)**2)*step
    if plate.min() < 12*step or plate.max() > target.max()+5*step:
        raise ValueError("unstable torso depth estimate")
    pos = np.column_stack((center[0]+side*plate, center[1]+(u-200)*step, center[2]+(v-200)*step))
    cells = np.arange(len(pos)).reshape(rows, cols)[:-1, :-1].ravel()
    triangles = (cells[:, None] + [0, 1, cols, 1, cols+1, cols]).reshape(-1, 3)
    up, along = np.gradient(pos.reshape(rows, cols, 3), axis=(0, 1))
    normals = np.cross(along, up).reshape(-1, 3) * side
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return pos, normals, triangles[:, ::side], (y[keep], x[keep])


def _backing(hole, depth, center, side, step):
    """Fit a recessed plate to the intact depth envelope behind a moving seam."""
    lo, hi = hole.min(axis=0), hole.max(axis=0)
    span = max(hi - lo)
    # A weighted outer patch can move with the shoulder. The backing stays
    # on the spine and overlaps the gap without extending past the flank.
    rows = np.arange(max(0, lo[0]-span), min(len(depth), hi[0]+span+1))
    y, x = np.where(depth[rows] > 45*step)
    if not len(y):
        raise ValueError("no intact flank behind moving seam")
    rim = (rows[y], x)
    inset = np.median(depth[rim]) * .5
    intact = depth[rows] > inset + 10*step
    rows = rows[intact.any(axis=1)]
    intact = intact[intact.any(axis=1)]
    if not len(rows):
        raise ValueError("no space for torso backing")
    left = intact.argmax(axis=1) + 8
    right = depth.shape[1] - 9 - intact[:, ::-1].argmax(axis=1)
    core = (rows >= lo[0]) & (rows <= hi[0])
    if not core.any() or left[core].max() > lo[1] or right[core].min() < hi[1]:
        raise ValueError("insufficient interior width for torso backing")
    valid = left < right
    u = np.column_stack((left[valid], right[valid])).ravel()
    v = np.repeat(rows[valid], 2)
    uv = np.column_stack((u, v))
    pos = center + np.column_stack((np.full(len(u), side*inset), (uv-200)*step))
    normals = np.tile([float(side), 0., 0.], (len(u), 1))
    base = np.arange(0, len(u)-2, 2)
    faces = (base[:, None] + [0, 1, 2, 1, 3, 2]).reshape(-1, 3)[:, ::side]
    return pos, normals, faces, rim


def inspect_shell(source, rig, *, closed=False, torso=False, articulated=False):
    points, joints, weights, faces = _body_triangles(source, rig)
    head = next((i for i, joint in enumerate(rig.joints) if joint.semantic == "head"), None)
    if head is None:
        raise ValueError("missing head for rear helmet inspection")
    center = rest_world(rig)[head, :3, 3]
    step = np.ptp(points[:, 2]) / 1800
    depth, ids, bary = _rear(points, faces, center, step)
    gaps = list(openings(depth > center[1]))
    report = {"source_sha256": hashlib.sha256(source).hexdigest(), "closed": closed,
              "rear_openings_px": [len(h) for h in gaps], "liners": 0, "visual_approval": False}
    repairs = []
    if closed and gaps:
        repairs.append((_panel(np.concatenate(gaps), depth, center, step, points), ids, bary, "helmet"))
    if torso:
        from .rear_shell import Rim, inspect_posterior

        report["posterior"], back = inspect_posterior(points, faces, rig, closed=True)
        repairs.extend(back)
        # The same tunnel can also appear as a narrow side opening.
        # Re-project the reconstructed contour before fitting the flanks.
        shell_points, shell_faces = points, faces
        for (pos, _, triangles, _), *_ in back:
            shell_faces = np.vstack((shell_faces, triangles+len(shell_points)))
            shell_points = np.vstack((shell_points, np.column_stack((pos, np.ones(len(pos))))))
        report["flank_openings_px"] = {}
        for side, origin, depth, ids, bary, holes in _sides(shell_points, shell_faces, rig, step):
            report["flank_openings_px"][str(side)] = [len(h) for h in holes]
            for hole in holes:
                repairs.append((_flank(hole, depth, origin, side, step), ids, bary, "torso"))
                if articulated:
                    repairs.append((_backing(hole, depth, origin, side, step), ids, bary, "backing"))
    if not repairs:
        return source, report
    doc, original = _unpack_glb(source)
    binary = bytearray(original)
    parts = [p for node in doc["nodes"] if node.get("skin") == 0 and "mesh" in node
             for p in doc["meshes"][node["mesh"]]["primitives"]]
    if not parts or any(not p.get("extras", {}).get("fitted_hand") for p in parts[1:]):
        raise ValueError("shell repair needs one aligned body primitive plus optional fitted hands")
    prim = parts[0]
    mesh = next(m for m in doc["meshes"] if prim in m["primitives"])
    attrs = prim["attributes"]
    uv = _array(doc, original, attrs["TEXCOORD_0"], 2)
    pbr = doc["materials"][prim["material"]]["pbrMetallicRoughness"]
    texture = _texture(doc, original, pbr["baseColorTexture"])
    influence = np.zeros((len(points), len(rig.joints)))
    np.add.at(influence, (np.arange(len(points))[:, None], joints), weights)
    slots = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    order = np.array([slots.index(j.joint_id) for j in rig.joints])
    garment = None

    def put(data, kind, dtype="<f4", component=5126):
        values = np.asarray(data, dtype=dtype)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": values.nbytes})
        binary.extend(values.tobytes())
        binary.extend(b"\0" * (-len(binary) % 4))
        entry = {"bufferView": len(doc["bufferViews"])-1, "count": len(values),
                 "type": kind, "componentType": component}
        if kind == "VEC3":
            entry.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        doc["accessors"].append(entry)
        return len(doc["accessors"])-1

    for (pos, normals, triangles, rim), ids, bary, kind in repairs:
        binding = rim if kind == "rear_torso" and isinstance(rim, Rim) else None
        if binding is not None:
            rim = binding.samples
            if np.any(binding.anchors >= len(uv)):
                raise ValueError("posterior rim must be part of the original garment")
        if np.any(ids[rim] < 0) or np.any(ids[rim] >= len(faces)):
            raise ValueError("shell repairs require independent intact rim evidence")
        corners = faces[ids[rim]]
        if np.any(corners >= len(uv)):
            raise ValueError("shell support must come from the original body surface")
        coords = np.einsum("ni,nij->nj", bary[rim], uv[corners])
        color = _sample(texture, coords)
        # The rim crosses UV seams. Reuse a representative surface swatch.
        site = coords[np.linalg.norm(color - np.median(color, axis=0), axis=1).argmin()]
        mapped = np.tile(site, (len(pos), 1))
        if binding is not None:
            from .rear_shell import fabric_uv

            mapped, fit = fabric_uv(texture, uv, points, faces, pos, triangles, len(binding.anchors),
                                    mapped, report["posterior"]["pixel_m"])
            report.setdefault("surface_fits", []).append(fit)
            blend = binding.weights(influence, rig)
            if garment is None:
                normal = _array(doc, original, attrs["NORMAL"], 3) @ BASIS.T if "NORMAL" in attrs else None
                garment = (points[:len(uv), :3].copy(), normal,
                           joints[:len(uv)].copy(), weights[:len(uv)].copy())
            tucked = binding.tuck(*garment, (pos, normals, triangles, binding), blend, rig,
                                  report["posterior"]["pixel_m"])
            if tucked:
                report.setdefault("recessed_lips", []).append(tucked)
        else:
            # Interpolate a continuous weight field across a recessed surface
            # where the source has no trustworthy boundary to follow.
            projected = np.einsum("ni,nij->nj", bary[rim], influence[corners])
            bank = np.einsum("ni,nij->nj", bary[rim], points[corners, :3])
            stride = max(1, len(bank) // 800)
            bank, projected = bank[::stride], projected[::stride]
            distance = np.linalg.norm(pos[:, None] - bank, axis=2)
            blend = ((distance**2 + (5*step)**2)**-1) @ projected
            if kind in {"torso", "rear_torso"}:
                # A side plate follows the mean transform of its mounting rim.
                blend = .28 * blend / blend.sum(axis=1, keepdims=True) + .72 * projected.mean(axis=0)
            elif kind == "backing":
                blend[:] = 0
                blend[:, [j.joint_id for j in rig.joints].index("spine_02")] = 1.
        bones = np.argsort(-blend, axis=1)[:, :4]
        values = np.take_along_axis(blend, bones, axis=1)
        values /= values.sum(axis=1, keepdims=True)
        if binding is not None:
            size = len(binding.anchors)
            bones[:size] = joints[binding.anchors]
            values[:size] = weights[binding.anchors]
        mesh["primitives"].append({
            "material": prim["material"], "indices": put(triangles.ravel(), "SCALAR", "<u4", 5125),
            "attributes": {
                "POSITION": put(pos @ BASIS, "VEC3"), "NORMAL": put(normals @ BASIS, "VEC3"),
                "TEXCOORD_0": put(mapped, "VEC2"),
                "JOINTS_0": put(order[bones], "VEC4", "<u2", 5123),
                "WEIGHTS_0": put(values, "VEC4"),
            },
        })
        report["liners"] += 1
    if report.get("recessed_lips"):
        xyz, normal, joint, weight = garment
        attrs["POSITION"] = put(xyz @ BASIS, "VEC3")
        if normal is not None:
            attrs["NORMAL"] = put(normal @ BASIS, "VEC3")
        attrs["JOINTS_0"] = put(order[joint], "VEC4", "<u2", 5123)
        attrs["WEIGHTS_0"] = put(weight, "VEC4")
    doc["buffers"][0]["byteLength"] = len(binary)
    result = _pack_glb(doc, binary)
    measured, _, _, triangles = _body_triangles(result, rig)
    after, _, _ = _rear(measured, triangles, center, step)
    if closed and list(openings(after > center[1])):
        raise ValueError("rear helmet closure left a visible opening")
    if torso and any(record[-1] for record in _sides(measured, triangles, rig, step)):
        raise ValueError("torso closure left a visible opening")
    if torso and inspect_posterior(measured, triangles, rig)[0]["candidates"]:
        raise ValueError("posterior closure left a visible opening")
    report["remaining_protected_openings"] = 0
    report["sha256"] = hashlib.sha256(result).hexdigest()
    return result, report
