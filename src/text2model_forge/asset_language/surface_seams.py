"""Equalize the two bilinear samples at a smooth physical UV cut.

Constrain only chart borders whose paired triangles meet in 3D, preserving
the original topology, alpha, shading normals and every interior texel.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image

from .appearance_audit import _sample, _texture
from .face_detail import _display, _linear
from .texture_regions import _array, _replace_image, _source


def _pairs(xyz, faces, uv, normals):
    """Match opposite half edges by exact endpoints, including duplicated vertices."""
    _, reverse = np.unique(xyz, axis=0, return_inverse=True)
    indices = reverse.ravel()
    edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
    ends = indices[edges]
    flipped = ends[:, 0] > ends[:, 1]
    edges[flipped] = edges[flipped, ::-1]
    ends[flipped] = ends[flipped, ::-1]
    key = ends[:, 0] * np.int64(len(xyz)) + ends[:, 1]
    order = np.argsort(key)
    adjacent = np.diff(key[order]) == 0
    # A cut must have exactly two incident, consistently oriented triangles.
    pair = adjacent & ~np.r_[False, adjacent[:-1]] & ~np.r_[adjacent[1:], False]
    i, j = order[:-1][pair], order[1:][pair]
    a, b = edges[i], edges[j]
    valid = (flipped[i] != flipped[j]) & np.any(uv[a] != uv[b], axis=(1, 2))
    v = xyz[faces]
    area = np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0])
    direction = area / np.maximum(np.linalg.norm(area, axis=1, keepdims=True), 1.e-12)
    # Sharp physical folds may intentionally separate materials.
    valid &= (direction[i % len(faces)] * direction[j % len(faces)]).sum(axis=1) > .5
    if normals is not None:
        valid &= (normals[a]*normals[b]).sum(axis=2).min(axis=1) > .5
    return uv[np.stack((a[valid], b[valid]), axis=1)]


def _measure(pairs, texture):
    """Check endpoints and a separate point per edge after decoding the GLB."""
    points = np.array([0., .375, 1.])[:, None, None, None]
    samples = (1-points)*pairs[:, :, 0] + points*pairs[:, :, 1]
    rgb = _display(_sample(texture, samples.reshape(-1, 2))).reshape(-1, 2, 3)
    error = np.abs(rgb[:, 0]-rgb[:, 1]).mean(axis=1)
    return dict(samples=len(error), rgb_mae=float(error.mean()), rgb_p95=float(np.percentile(error, 95)))


def _operator(pairs, width, height, sampler):
    # Sample at least once per texel along the denser side of each cut.
    lengths = np.linalg.norm((pairs[:, :, 1]-pairs[:, :, 0])*[width, height], axis=2)
    counts = np.maximum(np.ceil(lengths.max(axis=1)).astype(int), 1)
    if counts.sum() > 1_500_000:
        raise ValueError("UV seam sampling exceeds the CPU workspace budget")
    index = np.repeat(np.arange(len(counts)), counts)
    t = ((np.arange(len(index))+.5 - (counts.cumsum()-counts)[index])/counts[index])[:, None, None]
    p = ((1-t)*pairs[index, :, 0] + t*pairs[index, :, 1])*[width, height] - .5
    base = np.floor(p).astype(int)
    u, v = (p - base).transpose(2, 0, 1)
    weight = np.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v), axis=2)
    weight[:, 1] *= -1

    def address(coord, size, key):
        # Within a single UV tile, mirrored and clamped edge taps coincide.
        mode = sampler.get(key, 10497)
        if mode == 10497:
            return coord % size
        if mode in (33071, 33648):
            return coord.clip(0, size-1)
        raise ValueError("unsupported atlas wrap mode")

    col = address(base[:, :, 0, None]+[0, 1, 0, 1], width, "wrapS")
    row = address(base[:, :, 1, None]+[0, 0, 1, 1], height, "wrapT")
    taps = (row*width+col).reshape(-1, 8)
    # Index the active palette without sorting all eight taps of every row.
    remap = np.zeros(width*height, np.int32)
    remap[taps] = 1
    active = np.flatnonzero(remap)
    remap[active] = np.arange(len(active), dtype=np.int32)
    return active, remap[taps], weight.reshape(-1, 8).astype(np.float32)


def _solve(colors, taps, weight):
    """Minimize ||B x||² with a diagonal native-color prior.

    Each row of B subtracts one bilinear sample from another. Its absolute
    row sum is two, so 2 diag(|B|.T @ 1) bounds the normal matrix above.
    This gives stable iterations even at a junction of many charts.
    """
    mass = np.bincount(taps.ravel(), weights=np.abs(weight).ravel(), minlength=len(colors))
    penalty = .05 * np.maximum(mass, 1.)
    step = 1 / (2*mass + penalty)
    result = colors.copy()
    for channel in range(3):
        original = _linear(colors[:, channel])
        values = original.copy()
        for _ in range(8):
            difference = np.einsum("ij,ij->i", weight, values[taps])
            gradient = np.bincount(taps.ravel(), weights=(weight*difference[:, None]).ravel(),
                                   minlength=len(colors))
            values = np.clip(values - step*(gradient + penalty*(values-original)), 0, 1)
        result[:, channel] = np.rint(_display(values))
    return result


def refine_seams(source: bytes):
    """Return a new native GLB only if resampling confirms smoother UV joins."""
    digest = hashlib.sha256(source).hexdigest()
    report = dict(method="paired UV edge fit", source_sha256=digest, result_sha256=digest,
                  visual_approval=False, status="unchanged", changed_texels=0)
    doc, blob, mesh, part, mat, texture, encoded, uv, faces = _source(source, 0, 0)
    if (len(doc["meshes"]) != 1 or len(mesh["primitives"]) != 1 or doc.get("skins")
            or doc.get("animations") or part.get("targets")):
        raise ValueError("seam repair needs one native static surface before binding")
    attrs = part["attributes"]
    xyz = _array(doc, blob, attrs["POSITION"], 3)
    normals = _array(doc, blob, attrs["NORMAL"], 3) if "NORMAL" in attrs else None
    pairs = _pairs(xyz, faces, uv, normals)
    report["paired_edges"] = len(pairs)
    if not len(pairs):
        return source, dict(report, reason="no smooth paired UV cuts")
    sampler = doc["samplers"][texture["sampler"]] if "sampler" in texture else {}
    if sampler.get("magFilter") == 9728 or sampler.get("minFilter") in (9728, 9984, 9986):
        raise ValueError("seam repair requires bilinear filtering")
    with Image.open(io.BytesIO(encoded)) as image:
        if image.width * image.height > 4096**2:
            raise ValueError("atlas exceeds the local editing budget")
        atlas = np.array(image.convert("RGBA"))
    before = _measure(pairs, (atlas[:, :, :3], sampler))
    report.update(before=before, after=before)
    active, taps, weights = _operator(pairs, atlas.shape[1], atlas.shape[0], sampler)
    pixels = atlas.reshape(-1, 4)
    colors = pixels[active, :3]
    updated = _solve(colors, taps, weights)
    changed = int(np.any(updated != colors, axis=1).sum())
    if not changed:
        return source, dict(report, reason="matching edge colors")
    pixels[active, :3] = updated
    result, _ = _replace_image(doc, blob, 0, 0, part, mat, texture, atlas)
    out, data, _, _, material, *_ = _source(result, 0, 0)
    target = material["pbrMetallicRoughness"]["baseColorTexture"]
    after = _measure(pairs, _texture(out, data, target))
    if after["rgb_mae"] >= before["rgb_mae"] or after["rgb_p95"] > before["rgb_p95"]:
        return source, dict(report, reason="edge error did not improve", candidate=after)
    report.update(after=after, changed_texels=changed, status="unreviewed UV repair",
                  result_sha256=hashlib.sha256(result).hexdigest())
    return result, report
