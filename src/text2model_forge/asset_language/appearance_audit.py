"""Fast, unlit CPU inspection of a reconstructed GLB and its exported paint.

Every review image samples the GLB itself. The aligned front view is the only
source of observed color. Internal rear contrast measures visible detail, not
agreement with an unseen reference.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image

from .rig_import import _world_matrices
from .texture_regions import _array
from .timing import _item, _unpack_glb


def _first_hit(pixels, depth, faces, shape, *, unique_only=False, batch=50_000):
    """Rasterize orthographic triangles in batches of candidate pixels that fit the processor's cache."""
    height, width = shape
    zbuffer = np.full(height * width, -np.inf)
    ids = np.full(height * width, -1, dtype=np.int32)
    bary = np.zeros((height * width, 3), dtype=np.float32)
    coverage = np.zeros(height * width, np.uint32) if unique_only else None
    points = pixels[faces]
    low = np.maximum(np.ceil(points.min(axis=1)).astype(int), 0)
    high = np.minimum(np.floor(points.max(axis=1)).astype(int), [width - 1, height - 1])
    sizes = np.maximum(high - low + 1, 0)
    counts = sizes[:, 0] * sizes[:, 1]
    # A triangle between the pixel centres covers none of them.
    some = np.flatnonzero(counts)
    points, low, across, counts, deep = points[some], low[some], sizes[some, 0], counts[some], depth[faces[some]].T
    last = np.cumsum(counts)
    first = last - counts
    p0 = points[:, 0]
    a, b = (points[:, 1] - p0).T, (points[:, 2] - p0).T
    determinant = a[0] * b[1] - a[1] * b[0]
    valid = abs(determinant) >= 1e-9
    safe = np.where(valid, determinant, 1)
    for start in range(0, int(counts.sum()), batch):
        # A large triangle may begin in one batch and go on in the next. No image-sized allocation per face.
        end = min(start + batch, int(last[-1]))
        i, j = np.searchsorted(last, (start, end - 1), side="right")
        here = np.minimum(last[i:j + 1], end) - np.maximum(first[i:j + 1], start)
        face = np.repeat(np.arange(i, j + 1), here)
        row, column = np.divmod(np.arange(start, end) - first[face], across[face])
        x, y = low[face, 0] + column, low[face, 1] + row
        dx, dy = x - p0[face, 0], y - p0[face, 1]
        u = (dx * b[1][face] - dy * b[0][face]) / safe[face]
        v = (a[0][face] * dy - a[1][face] * dx) / safe[face]
        w = 1 - u - v
        inside = np.flatnonzero(valid[face] & (np.minimum(np.minimum(w, u), v) >= -1e-6))
        face, w, u, v = face[inside], w[inside], u[inside], v[inside]
        pixel = y[inside] * width + x[inside]
        if coverage is not None:
            np.add.at(coverage, pixel, 1)
        z = w * deep[0][face] + u * deep[1][face] + v * deep[2][face]
        nearer = z > zbuffer[pixel]
        np.maximum.at(zbuffer, pixel, z)
        best = nearer & (z == zbuffer[pixel])
        won = pixel[best]
        ids[won] = some[face[best]]
        bary[won, 0], bary[won, 1], bary[won, 2] = w[best], u[best], v[best]
    if coverage is not None:
        ids[coverage != 1] = -1
    return zbuffer.reshape(shape), ids.reshape(shape), bary.reshape((*shape, 3))


def rasterize(pixels, depth, faces, colors, shape):
    """First-hit z, face indices and interpolated vertex colors for projection."""
    zbuffer, ids, bary = _first_hit(pixels, depth, faces, shape)
    paint = np.full((*shape, 3), 128.0, dtype=np.float32)
    seen = ids >= 0
    paint[seen] = np.einsum("ij,ijk->ik", bary[seen], colors[faces[ids[seen]]])
    return zbuffer.astype(np.float32), ids, paint


def _texture(doc, blob, info):
    if info.get("texCoord", 0) != 0 or info.get("extensions"):
        raise ValueError("appearance audit requires untransformed UV set 0")
    texture = _item(doc["textures"], info["index"])
    sampler = _item(doc["samplers"], texture["sampler"]) if "sampler" in texture else {}
    image = _item(doc["images"], texture["source"])
    if "uri" in image:
        raise ValueError("appearance audit requires embedded image bytes")
    view = _item(doc["bufferViews"], image["bufferView"])
    start = view.get("byteOffset", 0)
    with Image.open(io.BytesIO(blob[start : start + view["byteLength"]])) as encoded:
        if encoded.width * encoded.height > 16_777_216:
            raise ValueError("appearance texture exceeds the local audit budget")
        return np.asarray(encoded.convert("RGB")), sampler


def _attribute(doc, blob, index, size, count, *, tiled=False):
    accessor = _item(doc["accessors"], index)
    if accessor["type"] != f"VEC{size}" or accessor["count"] != count:
        raise ValueError("invalid appearance attribute dimensions")
    values = _array(doc, blob, index, size)
    if values.dtype.kind == "u":
        if not accessor.get("normalized") or values.dtype.itemsize > 2:
            raise ValueError("expected normalized color or UV attributes")
        values = values / np.iinfo(values.dtype).max
    if tiled and np.isfinite(values).all():
        return values
    if not np.isfinite(values).all() or values.min() < -1e-6 or values.max() > 1 + 1e-6:
        raise ValueError(
            "appearance audit requires unit colors and UVs within one tile"
        )
    return np.clip(values, 0, 1)


def _load(data):
    """Read static geometry directly to preserve the GLB's UV and color spaces."""
    doc, blob = _unpack_glb(data)
    if doc.get("skins") or doc.get("animations"):
        raise ValueError("inspect the static surface before rigging")
    return _surface(doc, blob)


def _surface(doc, blob):
    """Sample mesh coordinates. A skinned input must first be verified at bind."""
    parents, world = _world_matrices(doc["nodes"])
    if len(doc["scenes"]) != 1 or set(doc["scenes"][0]["nodes"]) != set(
        range(len(world))
    ) - set(parents):
        raise ValueError(
            "appearance audit requires a single scene with no hidden nodes"
        )
    vertices, faces, materials, two_sided = [], [], [], []
    offset = 0
    for i, node in enumerate(doc["nodes"]):
        if "mesh" not in node:
            continue
        for part in _item(doc["meshes"], node["mesh"])["primitives"]:
            if (
                part.get("mode", 4) != 4
                or part.get("targets")
                or part.get("extensions")
            ):
                raise ValueError("appearance audit requires triangles")
            attrs = part["attributes"]
            points = _array(doc, blob, attrs["POSITION"], 3)
            indices = (
                _array(doc, blob, part["indices"], 1).ravel()
                if "indices" in part
                else np.arange(len(points))
            )
            if (
                indices.dtype.kind not in "ui"
                or not indices.size
                or indices.size % 3
                or indices.max() >= len(points)
                or not np.isfinite(points).all()
            ):
                raise ValueError("invalid triangle surface")
            vertices.append(points @ world[i, :3, :3].T + world[i, :3, 3])
            faces.append(indices.reshape(-1, 3).astype(int) + offset)
            material = (
                _item(doc["materials"], part["material"]) if "material" in part else {}
            )
            two_sided.append(np.full(len(faces[-1]), bool(material.get("doubleSided"))))
            if material.get("alphaMode", "OPAQUE") != "OPAQUE":
                raise ValueError("appearance audit requires opaque materials")
            pbr = material.get("pbrMetallicRoughness", {})
            factor = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3])
            if (
                factor.shape != (3,)
                or not np.isfinite(factor).all()
                or factor.min() < 0
                or factor.max() > 1
            ):
                raise ValueError("invalid base color factor")
            colors = uv = texture = None
            if "COLOR_0" in attrs:
                accessor = _item(doc["accessors"], attrs["COLOR_0"])
                channels = {"VEC3": 3, "VEC4": 4}[accessor["type"]]
                colors = _attribute(doc, blob, attrs["COLOR_0"], channels, len(points))[
                    :, :3
                ]
            if "baseColorTexture" in pbr:
                texture = _texture(doc, blob, pbr["baseColorTexture"])
                uv = _attribute(doc, blob, attrs["TEXCOORD_0"], 2, len(points), tiled=bool(doc.get("skins")))
            materials.append(
                (offset, offset + len(points), factor, colors, uv, texture)
            )
            offset += len(points)
    if not faces:
        raise ValueError("no surface to inspect")
    return (
        np.concatenate(vertices),
        np.concatenate(faces),
        materials,
        np.concatenate(two_sided),
    )


def _sample(source, uv):
    """Bilinear GLB base-color sampling in linear light at texel centers."""
    texture, sampler = source

    def address(index, size, key):
        mode = sampler.get(key, 10497)
        if mode == 10497:  # repeat
            return index % size
        if mode == 33648:
            folded = index % (2 * size)
            return np.minimum(folded, 2 * size - 1 - folded)
        if mode == 33071:
            return index.clip(0, size - 1)
        raise ValueError("unsupported glTF texture wrapping")

    height, width = texture.shape[:2]
    points = uv * [width, height] - 0.5
    left, top = np.floor(points).astype(int).T
    u, v = (points - np.column_stack((left, top))).T
    channels = np.arange(256) / 255
    linear = np.where(
        channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4
    )
    result = np.zeros((len(uv), 3))
    for x, wx in ((left, 1 - u), (left + 1, u)):
        for y, wy in ((top, 1 - v), (top + 1, v)):
            texels = texture[address(y, height, "wrapT"), address(x, width, "wrapS")]
            result += linear[texels] * (wx * wy)[:, None]
    return result


def _render(vertices, faces, materials, two_sided, center, scale, shape):
    pixels = vertices[:, :2] * [scale, -scale] + center
    # In glTF a single-sided surface disappears from behind. Culling before
    # sampling also keeps a flat billboard from passing as a complete back.
    a, b, c = vertices[faces, :2].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    facing = ab[:, 0] * ac[:, 1] > ab[:, 1] * ac[:, 0]
    faces = faces[facing | two_sided]
    depth, ids, bary = _first_hit(pixels, vertices[:, 2], faces, shape)
    seen = ids >= 0
    triangles = faces[ids[seen]]
    weights = bary[seen]
    linear = np.ones((len(triangles), 3))
    for first, end, factor, colors, uv, texture in materials:
        selected = (triangles[:, 0] >= first) & (triangles[:, 0] < end)
        indices = triangles[selected] - first
        linear[selected] *= factor
        if colors is not None:
            linear[selected] *= np.einsum(
                "ij,ijk->ik", weights[selected], colors[indices]
            )
        if texture is not None:
            coords = np.einsum("ij,ijk->ik", weights[selected], uv[indices])
            linear[selected] *= _sample(texture, coords)
    display = np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    image = np.full((*shape, 3), 128, dtype=np.uint8)
    image[seen] = np.rint(np.clip(display, 0, 1) * 255).astype(np.uint8)
    return image, depth, seen


def _observed_area(vertices, faces, two_sided, center, scale, depth, mask):
    """Estimate source-visible surface area with three samples per triangle."""
    triangles = vertices[faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    area = np.linalg.norm(cross, axis=1)
    front = (cross[:, 2] > 0) | two_sided
    if area.sum() <= 0:
        raise ValueError("zero-area reconstruction")
    candidates = triangles[front]
    observed = np.zeros(len(candidates))
    height, width = mask.shape
    for corner in range(3):
        point = candidates.sum(axis=1) / 6 + candidates[:, corner] / 2
        x, y = np.rint(point[:, :2] * [scale, -scale] + center).astype(int).T
        inside = (0 <= x) & (x < width) & (0 <= y) & (y < height)
        x, y = x[inside], y[inside]
        # One projected pixel of depth tolerance for centroid rounding.
        observed[inside] += mask[y, x] & (
            abs(depth[y, x] - point[inside, 2]) <= 1 / scale
        )
    return float((area[front] * observed).sum() / (3 * area.sum()))


def _detail(rgb, mask):
    """Average absolute luminance gradient, excluding silhouette transitions."""
    luma = rgb @ [0.2126, 0.7152, 0.0722]
    horizontal = mask[:, :-1] & mask[:, 1:]
    vertical = mask[:-1] & mask[1:]
    count = int(horizontal.sum() + vertical.sum())
    if not count:
        return None
    total = (
        abs(np.diff(luma, axis=1)[horizontal]).sum()
        + abs(np.diff(luma, axis=0)[vertical]).sum()
    )
    return float(total / count)


def _landmarks(reference, image, mask, points, radius, prefix, images):
    report = {}
    for name, (x, y) in points.items():
        visible = 0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]
        report[name] = {
            "visible": bool(visible),
            "rgb_mae": float(abs(reference[y, x].astype(float) - image[y, x]).mean())
            if visible
            else None,
        }
        crop = (x - radius, y - radius, x + radius + 1, y + radius + 1)
        images[f"{prefix}_{name}"] = Image.fromarray(image).crop(crop)
        images[f"reference_{name}"] = Image.fromarray(reference).crop(crop)
    return report


def audit_appearance(
    source,
    rgba,
    projected=None,
    *,
    front_axis="+x",
    up_axis="+z",
    max_side=640,
    landmarks=None,
):
    """Measure an isolated orthographic reference against actual static GLB colors.

    The raw GLB uses the declared axes. An optional projected GLB uses Forge's
    Y-up, +Z-front convention. All landmark coordinates refer to source pixels.
    The observed area is a visibility estimate, independent of paint confidence.
    """
    from .reference_projection import _axis

    if not 32 <= max_side <= 2048:
        raise ValueError("audit image size must be 32–2048")
    up, front = _axis(up_axis), _axis(front_axis)
    if up @ front:
        raise ValueError("front and up axes must be perpendicular")
    basis = np.stack((np.cross(up, front), up, front), axis=1)
    original = rgba.convert("RGBA")
    image = original.copy()
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    foreground = np.asarray(image)[:, :, 3] >= 128
    rows, cols = np.where(foreground)
    if len(rows) < 2 or rows.max() == rows.min() or foreground.all():
        raise ValueError("appearance audit needs an isolated foreground")
    center = [(cols.min() + cols.max()) / 2, (rows.min() + rows.max()) / 2]
    composite = Image.new("RGB", image.size, (128, 128, 128))
    composite.paste(image, mask=image.getchannel("A"))
    reference = np.asarray(composite)
    images = {"reference": composite}
    points = {
        name: (
            round((x + 0.5) * image.width / original.width - 0.5),
            round((y + 0.5) * image.height / original.height - 0.5),
        )
        for name, (x, y) in (landmarks or {}).items()
    }
    if set(points).intersection({"front", "side", "back"}):
        raise ValueError("landmark names must not shadow review views")
    stages = [("raw", source, basis)]
    if projected is not None:
        stages.append(("projected", projected, np.eye(3)))
    report = {"resolution": list(image.size), "reference_views": ["front"]}
    for stage, data, transform in stages:
        vertices, faces, materials, two_sided = _load(data)
        vertices = vertices @ transform
        vertices -= (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        extent = np.ptp(vertices[:, 1])
        if extent <= 0:
            raise ValueError("zero-height reconstruction")
        scale = (rows.max() - rows.min()) / extent
        rgb, depth, seen = _render(
            vertices, faces, materials, two_sided, center, scale, foreground.shape
        )
        images[f"{stage}_front"] = Image.fromarray(rgb)
        side = vertices[:, [2, 1, 0]] * [-1, 1, 1]
        for label, view in (("side", side), ("back", vertices * [-1, 1, -1])):
            other, _, visible = _render(
                view, faces, materials, two_sided, center, scale, foreground.shape
            )
            images[f"{stage}_{label}"] = Image.fromarray(other)
        matched = seen & foreground
        observed = _observed_area(
            vertices, faces, two_sided, center, scale, depth, foreground
        )
        features = _landmarks(
            reference,
            rgb,
            matched,
            points,
            max(4, round(image.height / 18)),
            stage,
            images,
        )
        detail = _detail(reference, matched)
        front_detail = _detail(rgb, matched)
        back_detail = _detail(other, visible)
        report[stage] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "front_visible_pixels": int(seen.sum()),
            "back_visible_pixels": int(visible.sum()),
            "silhouette_iou": float(matched.sum() / (seen | foreground).sum()),
            "reference_coverage": float(matched.sum() / foreground.sum()),
            "visible_surface_fraction": observed,
            "inferred_surface_fraction": 1 - observed,
            "front_rgb_mae": float(
                abs(rgb[matched].astype(float) - reference[matched]).mean()
            )
            if matched.any()
            else None,
            "front_detail_ratio": front_detail / detail
            if detail and front_detail is not None
            else None,
            "back_detail_ratio": back_detail / detail
            if detail and back_detail is not None
            else None,
            "landmarks": features,
            "observed_landmarks": sum(item["visible"] for item in features.values()),
            "total_landmarks": len(features),
        }
    return report, images
