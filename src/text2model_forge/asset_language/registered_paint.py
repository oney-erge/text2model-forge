"""Optional local detail repair on a native PBR atlas from a registered view."""

from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image, ImageFilter

from .appearance_audit import _first_hit, audit_appearance
from .reference_review import LIMITS
from .rig_import import _world_matrices
from .texture_regions import _array, _replace_image, _source


def refine_view(source: bytes, reference: Image.Image, *, view="front"):
    """Edit one visible view of a Y-up +Z-front D2 body without UV unwrapping.

    Keep the low-frequency lighting and metallic/roughness maps of the original.
    Reject ambiguous UV charts, silhouette edges, hidden and grazing surfaces.
    """
    if view not in ("front", "back"):
        raise ValueError("expected front or back")
    axis = "+z" if view == "front" else "-z"
    raw, before = audit_appearance(source, reference, front_axis=axis, up_axis="+y")
    stats = raw["raw"]
    if (stats["silhouette_iou"] < LIMITS["min_silhouette_iou"]
            or stats["reference_coverage"] < LIMITS["min_reference_coverage"]
            or stats["front_rgb_mae"] > LIMITS["max_front_rgb_mae"]):
        raise ValueError("view does not register with this mesh, inspect the source and axes")
    doc, blob, mesh, part, mat, texture, encoded, uv, faces = _source(source, 0, 0)
    if len(doc["meshes"]) != 1 or len(mesh["primitives"]) != 1:
        raise ValueError("detail repair needs one native material on one mesh")
    _, world = _world_matrices(doc["nodes"])
    transform = next(world[i] for i, node in enumerate(doc["nodes"]) if node.get("mesh") == 0)
    xyz = _array(doc, blob, part["attributes"]["POSITION"], 3)
    xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
    if view == "back":
        xyz *= [-1, 1, -1]
    with Image.open(io.BytesIO(encoded)) as image:
        if image.width * image.height > 4096**2:
            raise ValueError("native texture exceeds 4096² pixels")
        atlas = np.asarray(image.convert("RGBA")).copy()
    rgba = reference.convert("RGBA")
    rgba.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    alpha = rgba.getchannel("A")
    rows, cols = np.where(np.asarray(alpha) >= 128)
    scale = np.ptp(rows) / np.ptp(xyz[:, 1])
    center = (xyz.min(0) + xyz.max(0)) / 2
    origin = np.array([(cols.min() + cols.max()) / 2, (rows.min() + rows.max()) / 2])
    pixels = (xyz[:, :2] - center[:2]) * [scale, -scale] + origin
    rgb = rgba.convert("RGB")
    radius = min(4, max(1, round(rgba.height / 360)))
    # Use a local contrast residual rather than baking the reference's studio
    # lighting onto a metal surface. Limit the low-frequency color change.
    target = np.asarray(rgb, dtype=np.float32)
    smooth = np.asarray(rgb.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
    mask = np.asarray(alpha.filter(ImageFilter.MinFilter(2 * radius + 1))) >= 250
    tri = xyz[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    facing = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
    depth, _, _ = _first_hit(pixels, xyz[:, 2], faces[facing > 0], mask.shape)
    # Only a texel covered by one UV triangle can be changed safely.
    _, indices, bary = _first_hit(
        uv * [atlas.shape[1], atlas.shape[0]] - 0.5, np.zeros(len(uv)), faces,
        atlas.shape[:2], unique_only=True,
    )
    valid = (indices >= 0) & (facing[indices] > 0.25)
    # Bilinear filtering can pull a neighbouring front chart into an unrelated
    # back chart. Protect the four sampler taps of every rear review pixel.
    thumbnail = reference.convert("RGBA")
    thumbnail.thumbnail((640, 640), Image.Resampling.LANCZOS)
    r, c = np.where(np.asarray(thumbnail)[:, :, 3] >= 128)
    zoom = np.ptp(r) / np.ptp(xyz[:, 1])
    opposite = (xyz[:, :2] - center[:2]) * [-zoom, -zoom] + [
        (c.min() + c.max()) / 2, (r.min() + r.max()) / 2,
    ]
    rear_faces = faces if mat.get("doubleSided") else faces[facing < 0]
    _, ids, weights = _first_hit(opposite, -xyz[:, 2], rear_faces, thumbnail.size[::-1])
    seen = ids >= 0
    coords = np.einsum("ij,ijk->ik", weights[seen], uv[rear_faces[ids[seen]]])
    col, row = np.floor(coords * [atlas.shape[1], atlas.shape[0]] - 0.5).astype(int).T
    for dx in (0, 1):
        for dy in (0, 1):
            valid[(row + dy) % atlas.shape[0], (col + dx) % atlas.shape[1]] = False
    v, u = np.where(valid)
    count = 0
    for start in range(0, len(v), 100_000):
        sl = slice(start, start + 100_000)
        a, b = v[sl], u[sl]
        ids = indices[a, b]
        position = np.einsum("ij,ijk->ik", bary[a, b], tri[ids])
        px = (position[:, :2] - center[:2]) * [scale, -scale] + origin
        x, y = np.rint(px).astype(int).T
        x = x.clip(0, rgba.width - 1)
        y = y.clip(0, rgba.height - 1)
        keep = mask[y, x] & (abs(depth[y, x] - position[:, 2]) * scale <= 1)
        a, b, x, y = a[keep], b[keep], x[keep], y[keep]
        actual = atlas[a, b, :3].astype(float)
        weight = np.clip((facing[ids[keep]] - 0.25) / 0.55, 0, 1)[:, None]
        detail = target[y, x] - smooth[y, x]
        base = 0.35 * (smooth[y, x] - actual)
        delta = weight * np.clip(base + 0.75 * detail, -50, 50)
        color = np.clip(np.rint(actual + delta), 0, 255).astype(np.uint8)
        count += int(np.any(actual != color, axis=1).sum())
        atlas[a, b, :3] = color
    if not count:
        raise ValueError("no safely registered detail changes")
    data, _ = _replace_image(doc, blob, 0, 0, part, mat, texture, atlas)
    post, after = audit_appearance(data, reference, front_axis=axis, up_axis="+y")
    updated = post["raw"]
    if updated["front_rgb_mae"] >= stats["front_rgb_mae"]:
        raise ValueError("texture edit did not reduce registered color error")
    if not np.array_equal(np.asarray(before["raw_back"]), np.asarray(after["raw_back"])):
        raise ValueError("opposite view would change, keep the original material")
    return data, {
        "status": "unreviewed detail repair", "view": view, "visual_approval": False,
        "source_sha256": stats["sha256"], "result_sha256": hashlib.sha256(data).hexdigest(),
        "changed_texels": count, "before": stats, "after": updated,
        "opposite_view_pixels_unchanged": True,
    }
