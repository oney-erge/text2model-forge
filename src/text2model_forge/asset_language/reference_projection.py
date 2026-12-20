"""Restore high-resolution visible details from a calibrated front concept.

The input is a static vertex-colored reconstruction and its original transparent,
approximately orthographic front image. The hidden surface keeps its reconstructed
colors. No camera or face identity is inferred from an arbitrary photograph.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
import trimesh
from PIL import Image

from .timing import _unpack_glb


def _rasterize(pixels, depth, faces, colors, shape):
    """Orthographic first-hit depth, triangle IDs and unlit vertex colors."""
    height, width = shape
    zbuffer = np.full(shape, -np.inf, dtype=np.float32)
    ids = np.full(shape, -1, dtype=np.int32)
    paint = np.full((*shape, 3), 128.0, dtype=np.float32)
    for i, face in enumerate(faces):
        p = pixels[face]
        low = np.maximum(np.ceil(p.min(axis=0)).astype(int), 0)
        high = np.minimum(np.floor(p.max(axis=0)).astype(int), [width - 1, height - 1])
        if np.any(high < low):
            continue
        a, b = p[1] - p[0], p[2] - p[0]
        determinant = a[0] * b[1] - a[1] * b[0]
        if abs(determinant) < 1e-9:
            continue
        yy, xx = np.mgrid[low[1] : high[1] + 1, low[0] : high[0] + 1]
        dx, dy = xx - p[0, 0], yy - p[0, 1]
        u = (dx * b[1] - dy * b[0]) / determinant
        v = (a[0] * dy - a[1] * dx) / determinant
        w = 1.0 - u - v
        weights = np.stack((w, u, v), axis=-1)
        z = weights @ depth[face]
        visible = (weights.min(axis=-1) >= -1e-6) & (z > zbuffer[yy, xx])
        rows, cols = yy[visible], xx[visible]
        zbuffer[rows, cols] = z[visible]
        ids[rows, cols] = i
        paint[rows, cols] = weights[visible] @ colors[face]
    return zbuffer, ids, paint


def _axis(name):
    if name not in {"+x", "-x", "+y", "-y", "+z", "-z"}:
        raise ValueError("expected a signed coordinate axis")
    result = np.zeros(3)
    result["xyz".index(name[1])] = 1.0 if name[0] == "+" else -1.0
    return result


def _vertex_normals(mesh):
    triangles = np.asarray(mesh.vertices)[mesh.faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    summed = np.zeros_like(mesh.vertices, dtype=float)
    for i in range(3):
        np.add.at(summed, mesh.faces[:, i], normals)
    return summed / np.maximum(np.linalg.norm(summed, axis=1, keepdims=True), 1e-12)


def _atlas_surface(
    mesh,
    normalized,
    basis,
    pixels,
    depth_values,
    depth_buffer,
    concept,
    foreground,
    extent,
    size,
):
    """Bake reference and reconstructed colors into one UV atlas on the CPU."""
    try:
        import xatlas
    except ImportError as exc:
        raise ValueError(
            "install xatlas to generate a reference texture atlas"
        ) from exc

    atlas = xatlas.Atlas()
    atlas.add_mesh(
        np.asarray(normalized, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.uint32),
    )
    options = xatlas.PackOptions()
    options.resolution = size
    options.padding = 4
    atlas.generate(pack_options=options)
    mapping, faces, uv = atlas[0]
    mapped_faces = mapping[faces]
    if not np.array_equal(np.sort(mapped_faces, axis=1), np.sort(mesh.faces, axis=1)):
        # xatlas may reorder faces. Prove that the triangle multiset survives.
        a = np.sort(mapped_faces, axis=1)
        b = np.sort(mesh.faces, axis=1)
        if not np.array_equal(a[np.lexsort(a.T)], b[np.lexsort(b.T)]):
            raise ValueError("UV atlas changed reconstructed triangles")
    width, height = atlas.width, atlas.height
    chart_pixels = np.column_stack(
        (uv[:, 0] * (width - 1), (1.0 - uv[:, 1]) * (height - 1))
    )
    image = np.zeros((height, width, 3), dtype=np.float32)
    filled = np.zeros((height, width), dtype=bool)
    normals = _vertex_normals(mesh) @ basis
    linear = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(float) / 255.0
    colors = 255.0 * np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055
    )
    ref_height, ref_width = foreground.shape
    for face, originals in zip(faces, mapped_faces):
        p = chart_pixels[face]
        low = np.maximum(np.ceil(p.min(axis=0)).astype(int), 0)
        high = np.minimum(np.floor(p.max(axis=0)).astype(int), [width - 1, height - 1])
        if np.any(high < low):
            continue
        a, b = p[1] - p[0], p[2] - p[0]
        determinant = a[0] * b[1] - a[1] * b[0]
        if abs(determinant) < 1e-9:
            continue
        yy, xx = np.mgrid[low[1] : high[1] + 1, low[0] : high[0] + 1]
        dx, dy = xx - p[0, 0], yy - p[0, 1]
        u = (dx * b[1] - dy * b[0]) / determinant
        v = (a[0] * dy - a[1] * dx) / determinant
        weights = np.stack((1.0 - u - v, u, v), axis=-1)
        inside = weights.min(axis=-1) >= -1e-6
        if not inside.any():
            continue
        bary = weights[inside]
        reference = bary @ pixels[originals]
        rx = np.clip(np.rint(reference[:, 0]).astype(int), 0, ref_width - 1)
        ry = np.clip(np.rint(reference[:, 1]).astype(int), 0, ref_height - 1)
        projected_depth = bary @ depth_values[originals]
        delta = np.abs(depth_buffer[ry, rx] - projected_depth)
        facing = np.clip((bary @ normals[originals, 2] - 0.08) / 0.72, 0.0, 1.0)
        visibility = np.clip(1.0 - delta / (0.012 * extent), 0.0, 1.0)
        weight = (
            facing * facing * (3.0 - 2.0 * facing) * visibility * foreground[ry, rx]
        )
        baseline = bary @ colors[originals]
        color = baseline * (1.0 - weight[:, None]) + concept[ry, rx] * weight[:, None]
        image[yy[inside], xx[inside]] = color
        filled[yy[inside], xx[inside]] = True
    # Grow chart colors into the unused padding for safe bilinear filtering.
    for _ in range(4):
        previous = filled.copy()
        for a, b in (
            (slice(1, None), slice(None, -1)),
            (slice(None, -1), slice(1, None)),
        ):
            fill = ~filled[a, :] & previous[b, :]
            image[a, :][fill] = image[b, :][fill]
            filled[a, :] |= fill
            fill = ~filled[:, a] & previous[:, b]
            image[:, a][fill] = image[:, b][fill]
            filled[:, a] |= fill
    encoded = Image.fromarray(np.clip(np.rint(image), 0, 255).astype(np.uint8))
    material = trimesh.visual.material.PBRMaterial(
        name="reference_atlas",
        baseColorTexture=encoded,
        metallicFactor=0.0,
        roughnessFactor=1.0,
    )
    result = trimesh.Trimesh(
        vertices=normalized[mapping],
        faces=faces,
        vertex_normals=normals[mapping],
        process=False,
    )
    result.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return (
        result.export(file_type="glb"),
        [width, height],
        (mapping, faces, uv, np.asarray(encoded)),
    )


def project_front(
    source: bytes,
    rgba: Image.Image,
    *,
    front_axis="+x",
    up_axis="+z",
    height_m=1.8,
    landmarks: dict[str, tuple[float, float]] | None = None,
    atlas_size: int | None = None,
):
    """Return a Y-up GLB, first-hit observation report and unlit comparison crops."""
    doc, _ = _unpack_glb(source)
    if doc.get("skins") or doc.get("animations"):
        raise ValueError(
            "reference projection requires the reconstruction before rigging"
        )
    mesh = trimesh.load(
        io.BytesIO(source), file_type="glb", force="mesh", process=False
    )
    if mesh.visual.kind != "vertex" or not mesh.faces.size:
        raise ValueError("expected a vertex-colored reconstructed triangle mesh")
    image = np.asarray(rgba.convert("RGBA"))
    foreground = image[:, :, 3] >= 128
    rows, cols = np.where(foreground)
    if not len(rows) or foreground.all():
        raise ValueError("reference needs an isolated foreground")
    up, front = _axis(up_axis), _axis(front_axis)
    if np.dot(up, front) or not 0 < height_m <= 20:
        raise ValueError("invalid view axes or height")
    basis = np.stack((np.cross(up, front), up, front), axis=1)
    vertices = np.asarray(mesh.vertices) @ basis
    extent = vertices[:, 1].max() - vertices[:, 1].min()
    if extent <= 1e-9:
        raise ValueError("mesh height is zero")
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    scale = (rows.max() - rows.min()) / extent
    pixels = (vertices[:, :2] - center[:2]) * [scale, -scale] + [
        (cols.min() + cols.max()) / 2,
        (rows.min() + rows.max()) / 2,
    ]
    faces = np.asarray(mesh.faces)
    colors = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(float)
    depth, hits, baseline = _rasterize(
        pixels, vertices[:, 2], faces, colors, foreground.shape
    )
    visible = hits >= 0
    intersection = int((visible & foreground).sum())
    union = int((visible | foreground).sum())
    iou = intersection / union
    if iou < 0.6:
        raise ValueError(f"front silhouette registration failed (IoU {iou:.3f})")
    normals = np.asarray(mesh.face_normals) @ basis
    centres = pixels[faces].mean(axis=1)
    xy = np.rint(centres).astype(int)
    height, width = foreground.shape
    inside = (
        (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    )
    selected = np.zeros(len(faces), dtype=bool)
    indexes = np.flatnonzero(inside & (normals[:, 2] > 0.12))
    x, y = xy[indexes, 0], xy[indexes, 1]
    face_depth = vertices[faces[indexes], 2].mean(axis=1)
    selected[indexes] = foreground[y, x] & (
        abs(depth[y, x] - face_depth) <= 0.008 * extent
    )
    if not selected.any() or selected.all():
        raise ValueError("could not isolate the visible front surface")
    # Blend the projected color towards the original near grazing angles. This
    # keeps the reconstructed back and most side colors outside the new texture.
    weight = np.zeros(foreground.shape, dtype=np.float32)
    safe = visible & foreground
    weight[safe] = np.clip((normals[hits[safe], 2] - 0.12) / 0.5, 0.0, 1.0)
    weight *= weight * (3.0 - 2.0 * weight)
    alpha = image[:, :, 3:4].astype(float) / 255.0
    concept = image[:, :, :3] * alpha + 128.0 * (1.0 - alpha)
    projected = np.clip(
        np.rint(baseline * (1.0 - weight[:, :, None]) + concept * weight[:, :, None]),
        0,
        255,
    ).astype(np.uint8)
    # Export one identical triangulated surface in two material primitives. A
    # shared vertex is duplicated at its material edge, with the same position
    # and normal. Geometry is otherwise unchanged apart from a uniform scale.
    normalized = vertices.copy()
    normalized[:, 0] -= center[0]
    normalized[:, 2] -= center[2]
    normalized[:, 1] -= vertices[:, 1].min()
    normalized *= height_m / extent
    vertex_normals = _vertex_normals(mesh) @ basis
    uv = np.column_stack(
        (pixels[:, 0] / (width - 1), 1.0 - pixels[:, 1] / (height - 1))
    )
    scene = trimesh.Scene()
    for label, mask in (
        ()
        if atlas_size
        else (("reference_front", selected), ("reconstructed_surface", ~selected))
    ):
        used, inverse = np.unique(faces[mask].ravel(), return_inverse=True)
        subset = trimesh.Trimesh(
            vertices=normalized[used],
            faces=inverse.reshape(-1, 3),
            vertex_normals=vertex_normals[used],
            process=False,
        )
        if label == "reference_front":
            material = trimesh.visual.material.PBRMaterial(
                name="projected_reference",
                baseColorTexture=Image.fromarray(projected),
                metallicFactor=0.0,
                roughnessFactor=1.0,
            )
            subset.visual = trimesh.visual.TextureVisuals(
                uv=uv[used], material=material
            )
        else:
            subset.visual = trimesh.visual.ColorVisuals(
                subset, vertex_colors=np.asarray(mesh.visual.vertex_colors)[used]
            )
        scene.add_geometry(subset, geom_name=label, node_name=label)
    atlas_dimensions = atlas_data = None
    if atlas_size is not None:
        if atlas_size not in (512, 1024, 2048, 4096):
            raise ValueError("atlas size must be 512, 1024, 2048 or 4096")
        glb, atlas_dimensions, atlas_data = _atlas_surface(
            mesh,
            normalized,
            basis,
            pixels,
            vertices[:, 2],
            depth,
            concept,
            foreground,
            extent,
            atlas_size,
        )
    else:
        glb = scene.export(file_type="glb")
    observations = {}
    for label, point in (landmarks or {}).items():
        x, y = (round(v) for v in point)
        face = int(hits[y, x]) if 0 <= x < width and 0 <= y < height else -1
        observations[label] = {
            "pixel": [x, y],
            "triangle": face if face >= 0 else None,
            "projected": bool(face >= 0 and selected[face]),
            "source_rgb": image[y, x, :3].tolist() if face >= 0 else None,
            "reconstructed_rgb": np.rint(baseline[y, x]).astype(int).tolist()
            if face >= 0
            else None,
            "projected_rgb": projected[y, x].tolist() if face >= 0 else None,
        }
        if atlas_data is not None and face >= 0:
            mapping, atlas_faces, atlas_uv, atlas_image = atlas_data
            original = faces[face]
            candidates = np.flatnonzero(
                np.all(
                    np.sort(mapping[atlas_faces], axis=1) == np.sort(original), axis=1
                )
            )
            if len(candidates) == 1:
                chart = atlas_faces[candidates[0]]
                points = pixels[mapping[chart]]
                bary = np.linalg.solve(np.vstack((points.T, np.ones(3))), [x, y, 1.0])
                uv_point = bary @ atlas_uv[chart]
                ax = int(
                    np.clip(
                        round(uv_point[0] * (atlas_image.shape[1] - 1)),
                        0,
                        atlas_image.shape[1] - 1,
                    )
                )
                ay = int(
                    np.clip(
                        round((1.0 - uv_point[1]) * (atlas_image.shape[0] - 1)),
                        0,
                        atlas_image.shape[0] - 1,
                    )
                )
                observations[label].update(
                    atlas_pixel=[ax, ay], atlas_rgb=atlas_image[ay, ax].tolist()
                )
    report = {
        "status": "unreviewed reference projection",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "sha256": hashlib.sha256(glb).hexdigest(),
        "source_triangles": len(faces),
        "projected_triangles": int(selected.sum()),
        "silhouette_iou": iou,
        "reference_pixels": int(foreground.sum()),
        "matched_pixels": intersection,
        "landmarks": observations,
        "height_m": height_m,
        "front_axis": front_axis,
        "up_axis": up_axis,
        "atlas_dimensions": atlas_dimensions,
    }
    return (
        glb,
        report,
        Image.fromarray(np.clip(np.rint(baseline), 0, 255).astype(np.uint8)),
        Image.fromarray(projected),
    )
