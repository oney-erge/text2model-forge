"""Transfer the source skin and albedo to a fitted grasp, keeping the body atlas intact."""

from __future__ import annotations

import io
import numpy as np
from PIL import Image

from .appearance_audit import _sample, _texture
from .rig_import import BASIS
from .texture_regions import _array
from .timing import _pack_glb, _unpack_glb


def _colors(pixels, xyz, samples):
    """Interpolate in linear light on the donor hand. UV splits count once."""
    _, ids = np.unique(xyz.round(6), axis=0, return_index=True)
    if len(ids) < 4:
        raise ValueError("missing hand surface samples")
    donor = xyz[ids]
    count = min(12, len(ids))
    chunks = []
    for first in range(0, len(samples), 192):
        query = samples[first:first+192]
        diff = query[:, None] - donor
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        near = np.argpartition(d2, count - 1, axis=1)[:, :count]
        distance = np.take_along_axis(d2, near, axis=1)
        # A smooth compact kernel suppresses stray background texels along UV cuts.
        bandwidth = np.maximum(np.median(distance, axis=1, keepdims=True), 1.e-12)
        w = np.exp(-distance / bandwidth)
        chunks.append(np.einsum("ij,ijk->ik", w / w.sum(1, keepdims=True), pixels[ids[near]]))
    return np.vstack(chunks)


def _distance_bands(axial, count):
    """Use physical distance along the donor, independent of triangulation density."""
    x = np.asarray(axial, float)
    span = np.ptp(x)
    if span <= 1.e-12:
        return np.array([.5]), [np.arange(len(x))]
    u = (x-x.min())/span
    bins = np.minimum((u*count).astype(int), count-1)
    groups = [np.flatnonzero(bins==k) for k in np.unique(bins)]
    return np.array([np.median(u[g]) for g in groups]), groups


def _material_boundary(colors, axial):
    """Fit one abrupt change only if it beats a gradual lighting ramp.

    Fit on the measured order along the open hand. Robust band medians
    tolerate exposed fingertips projecting into a glove and duplicated UVs.
    """
    count = min(32, len(colors) // 8)
    if count < 8:
        return None
    position, groups = _distance_bands(axial, count)
    count = len(groups)
    if count < 8:
        return None
    profile = np.sqrt([np.median(colors[g, :3], axis=0) for g in groups])
    center = np.median(profile, axis=0)
    # Compare with the best straight ramp as well as a constant.
    basis = np.column_stack((np.ones(count), position))
    ramp = basis @ np.linalg.lstsq(basis, profile, rcond=None)[0]
    cost = min(np.linalg.norm(profile-center), np.linalg.norm(profile-ramp))
    best = None
    cost *= .8
    for k in range(2, count-1):
        first, last = np.median(profile[:k], axis=0), np.median(profile[k:], axis=0)
        delta = np.linalg.norm(first-last)
        magnitude = max(np.linalg.norm(first), np.linalg.norm(last))
        if delta < max(.12, magnitude/3) or np.linalg.norm(profile[k]-profile[k-1]) < .3*delta:
            continue
        error = np.linalg.norm(np.vstack((profile[:k]-first, profile[k:]-last)))
        if error < cost:
            best = (float(position[k-1:k+1].mean()), np.concatenate(groups[:k]), np.concatenate(groups[k:]))
            cost = error
    return best


def _material_profile(colors, longitudinal, targets, local):
    """Preserve material transitions on the open hand after closing the geometry.

    A Euclidean lookup alone can leak exposed tips over the back of a glove.
    Work in surface order and constrain local colour using robust band statistics.
    """
    transition = _material_boundary(colors, longitudinal)
    if transition:
        boundary, near, far = transition
        result = local.copy()
        proximal = np.asarray(targets) < boundary
        for indices, chosen in ((near, proximal), (far, ~proximal)):
            scanned = colors[indices]
            center = np.median(scanned, axis=0)
            spread = np.median(np.abs(scanned-center), axis=0)
            result[chosen] = center + np.clip(local[chosen]-center, -spread, spread)
        return result
    ramp, bands = _distance_bands(longitudinal, max(1, min(24, len(colors) // 4)))
    typical = np.array([np.median(colors[ids], axis=0) for ids in bands])
    spread = np.array([np.median(abs(colors[ids]-m), axis=0) for ids, m in zip(bands, typical)])

    def interpolate(y):
        return np.stack([np.interp(targets, ramp, v) for v in y.T], axis=1)

    mid, scale = interpolate(typical), interpolate(spread)
    result = mid + np.clip(local-mid, -scale, scale)
    # Estimate a scalar illumination field only inside a continuous material.
    # A darkening shared by RGB channels is evidence of shading. Chromatic
    # edges, black texels, and changing surface parameters remain local.
    if len(bands) >= 4:
        rgb = typical[:, :3]
        level = np.linalg.norm(rgb, axis=1, keepdims=True)
        direction = rgb/np.maximum(level, 1.e-12)
        hue = np.median(direction, axis=0)
        difference = np.linalg.norm(direction-hue, axis=1)
        # Exclude other pigments from the illumination reference. A cuff
        # may occupy more than a quartile, so use median absolute deviation.
        median = np.median(difference)
        fence = max(median + 3*1.4826*np.median(abs(difference-median)), 1.e-6)
        agreement = np.exp(-.5*(difference/fence)**2)
        bright = np.quantile(level[difference<=fence], .8)
        # Estimate shading at the band scale, retaining much smaller
        # variations such as fine creases and overlapping UV islands.
        gain = np.clip(bright/np.maximum(level[:, 0], 1.e-12), 1., 4.)
        corrected = 1. + agreement*(gain-1.)
        # A single abrupt multiplicative correction produces a visible stripe
        # across a knuckle. Interpolate the corrected baseline, carrying the
        # original local contrast in proportion to the interpolated level.
        balanced = interpolate(typical[:, :3] * corrected[:, None])
        result[:, :3] *= balanced/np.maximum(mid[:, :3], 1.e-12)
    return np.clip(result, 0., 1.)


def _sample_parameters(texture, uv):
    """Metallic/roughness maps store linear data even for encoded PNGs."""
    pixels, sampler = texture
    height, width = pixels.shape[:2]
    p = uv * [width, height] - .5
    low = np.floor(p).astype(int)
    x, y = (p-low).T
    result = np.zeros((len(uv), 2))

    def address(i, n, key):
        mode = sampler.get(key, 10497)
        if mode == 33071:
            return i.clip(0, n-1)
        if mode == 33648:
            folded = i % (2*n)
            return np.minimum(folded, 2*n-1-folded)
        return i % n

    for dx, wx in enumerate((1-x, x)):
        for dy, wy in enumerate((1-y, y)):
            col = address(low[:, 0]+dx, width, "wrapS")
            row = address(low[:, 1]+dy, height, "wrapT")
            result += pixels[row, col, 1:] * (wx*wy)[:, None]
    return result / 255


def _pbr_field(doc, binary, values):
    """Represent two independent continuous material channels on a glTF primitive.

    glTF has no vertex roughness or metalness attribute. Four corner samples
    form a bilinear basis. UVs between texel centers then carry both fields
    exactly through interpolation on any triangle without adding UV cuts.
    """
    if np.ptp(values, axis=0).max() <= 1.e-6:
        return dict(roughnessFactor=float(values[0, 0]), metallicFactor=float(values[0, 1])), None
    corners = Image.new("RGB", (2, 2))
    corners.putdata([(0, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)])
    stream = io.BytesIO()
    corners.save(stream, format="PNG")
    encoded = stream.getvalue()
    binary.extend(b"\0" * (-len(binary) % 4))
    doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=len(encoded)))
    binary.extend(encoded)
    doc["images"].append(dict(bufferView=len(doc["bufferViews"])-1, mimeType="image/png"))
    doc.setdefault("samplers", []).append(dict(minFilter=9729, magFilter=9729, wrapS=33071, wrapT=33071))
    doc["textures"].append(dict(source=len(doc["images"])-1, sampler=len(doc["samplers"])-1))
    return dict(metallicRoughnessTexture=dict(index=len(doc["textures"])-1)), .25 + .5*values


def _wrist_blend(triangles, weights, slot, seam_size):
    """Diffuse influences through the wrist, keeping the cuff and rigid digits pinned."""
    mobile = (np.arange(len(weights)) >= seam_size) & (weights[:, slot] < 1.-1.e-5)
    if not mobile.any():
        return weights
    # Consistently oriented faces contribute each interior neighbour once.
    i, j = np.vstack((triangles[:, :2], triangles[:, 1:], triangles[:, [2, 0]])).T
    use = mobile[i]
    i, j = i[use], j[use]
    degree = np.bincount(i, minlength=len(weights))[mobile, None]
    if (degree == 0).any():
        raise ValueError("isolated palm vertex")
    result = weights.copy()
    for _ in range(32):
        total = np.zeros_like(result)
        np.add.at(total, i, result[j])
        result[mobile] = total[mobile] / degree
    return result


def bind_hand(source, socket, frame, fit, *, held=True):
    """Reindex a native skin and share the exact seam positions and joint weights."""
    doc, original = _unpack_glb(source)
    nodes = [n for n in doc["nodes"] if n.get("skin") == 0 and "mesh" in n]
    if len(nodes) != 1:
        raise ValueError("anatomical fitting requires a single native skin")
    mesh = doc["meshes"][nodes[0]["mesh"]]
    if any(p.get("extras", {}).get("fitted_hand") not in {"hand_l", "hand_r"} - {socket}
           for p in mesh["primitives"][1:]):
        raise ValueError("cannot refit this multi-material skin")
    part = mesh["primitives"][0]
    attrs = part["attributes"]
    widths = {"POSITION": 3, "NORMAL": 3, "TEXCOORD_0": 2, "JOINTS_0": 4, "WEIGHTS_0": 4}
    if (set(attrs) != set(widths) or part.get("targets") or part.get("mode", 4) != 4
            or doc.get("animations") or part.get("extensions")):
        raise ValueError("fit the grip on a native textured skin before animation")
    data = {k: _array(doc, original, attrs[k], w) for k, w in widths.items()}
    pos = data["POSITION"]
    uv = data["TEXCOORD_0"]
    faces = _array(doc, original, part["indices"], 1).reshape(-1, 3)
    new = np.asarray(fit["vertices"], float)
    triangles = np.asarray(fit["triangles"])
    keep = np.asarray(fit["keep"])
    samples = np.asarray(fit["source"], float)
    if (keep.shape != (len(faces),) or keep.dtype.kind != "b" or not keep.any() or keep.all()
            or new.ndim != 2 or not len(new) or new.shape[1] != 3 or new.shape != samples.shape
            or not np.isfinite(new).all() or not np.isfinite(samples).all()
            or triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
            or triangles.dtype.kind not in "iu" or triangles.min() < 0
            or triangles.max() >= len(pos) + len(new)):
        raise ValueError("invalid fitted hand geometry")
    retained, remap = np.unique(faces[keep], return_inverse=True)
    seam = np.unique(triangles[triangles < len(pos)])
    if not len(seam) or not np.isin(seam, retained).all():
        raise ValueError("fitted hand has no shared seam with retained wrist")
    new_ids = np.r_[seam, len(pos)+np.arange(len(new))]
    tri = np.searchsorted(new_ids, triangles)
    vertices = np.vstack([pos[seam], new @ BASIS])
    normal = np.zeros_like(vertices)
    a, b, c = vertices[tri].transpose(1, 0, 2)
    areas = np.cross(b-a, c-a)
    for column in tri.T:
        np.add.at(normal, column, areas)
    norms = np.linalg.norm(normal, axis=1, keepdims=True)
    if (norms[len(seam):] < 1e-13).any():
        raise ValueError("unused or degenerate fitted finger vertices")
    normal /= np.maximum(norms, 1e-13)
    # Preserve the exact donor tangent plane. Averaging with a cut edge
    # can fold the shading normal into a thin-walled cuff.
    normal[:len(seam)] = data["NORMAL"][seam]

    skin = doc["skins"][0]
    slot = [doc["nodes"][i]["name"] for i in skin["joints"]].index(socket)
    if held:
        doc["nodes"][skin["joints"][slot]].setdefault("extras", {})["forge_grasp"] = frame
    joints = np.zeros((len(vertices), 4), dtype="<u2")
    weights = np.zeros((len(vertices), 4), dtype="<f4")
    joints[:, 0], weights[:, 0] = slot, 1.
    joints[:len(seam)], weights[:len(seam)] = data["JOINTS_0"][seam], data["WEIGHTS_0"][seam]
    # Continue the original blend through the wrist, then let the fingers
    # move with the grip. Coalesce repeated joint slots before truncation.
    donor_ids = np.asarray(fit["seam"])
    rigidity = np.asarray(fit["rigidity"])
    if (donor_ids.shape != (len(new),) or donor_ids.dtype.kind not in "ui"
            or donor_ids.min() < 0 or donor_ids.max() >= len(pos)
            or rigidity.shape != (len(new),) or not np.isfinite(rigidity).all()
            or rigidity.min() < 0. or rigidity.max() > 1.):
        raise ValueError("invalid fitted palm influences")
    moving = np.flatnonzero(rigidity < 1)
    if len(moving):
        from ..articulation.motion import dense_to_sparse

        rows = donor_ids[moving]
        selected = len(seam) + moving
        dense = np.zeros((len(vertices), len(skin["joints"])))
        np.add.at(dense, (np.arange(len(vertices))[:, None], joints), weights)
        dense[selected, slot] = rigidity[moving]
        np.add.at(dense, (selected[:, None], data["JOINTS_0"][rows]),
                  data["WEIGHTS_0"][rows] * (1 - rigidity[moving, None]))
        blended = _wrist_blend(tri, dense, slot, len(seam))
        joints[selected], weights[selected] = dense_to_sparse(blended[selected], 4)
    pbr = doc["materials"][part["material"]]["pbrMetallicRoughness"]
    tex = _texture(doc, original, pbr["baseColorTexture"])
    donor = np.unique(faces[~keep])
    donor_xyz = pos[donor] @ BASIS.T
    packed = (_texture(doc, original, pbr["metallicRoughnessTexture"])
              if "metallicRoughnessTexture" in pbr else None)

    def read_surface(indices):
        coords = uv[indices]
        rgb = _sample(tex, coords) * np.asarray(pbr.get("baseColorFactor", [1.]*4))[:3]
        factors = np.array([pbr.get("roughnessFactor", 1.), pbr.get("metallicFactor", 1.)])
        params = np.tile(factors, (len(indices), 1))
        if packed:
            params *= _sample_parameters(packed, coords)
        return np.column_stack((rgb, params))

    scanned = read_surface(donor)
    field = _colors(scanned, donor_xyz, samples)
    field = _material_profile(scanned, donor_xyz @ frame["hand_axis"], fit["progress"], field)
    edge = read_surface(seam)
    # Match the original cuff through the proximal part of the palm.
    blend = np.clip((fit["progress"] - .1) / .2, 0., 1.)[:, None]
    blend *= blend * (3 - 2*blend)
    field = field * blend + _colors(edge, pos[seam] @ BASIS.T, new) * (1-blend)
    field = np.vstack([edge, field]).clip(0, 1)

    binary = bytearray(original)

    def store(values, key):
        index = key == "indices"
        component, dtype = (5125, "<u4") if index else (5123, "<u2") if key == "JOINTS_0" else (5126, "<f4")
        array = np.ascontiguousarray(values, dtype=dtype)
        if index:
            array = array.reshape(-1)
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=array.nbytes))
        binary.extend(array.tobytes())
        acc = dict(bufferView=len(doc["bufferViews"])-1, componentType=component, count=len(array),
                   type="SCALAR" if index else f"VEC{array.shape[1]}")
        if key == "POSITION":
            acc.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        doc["accessors"].append(acc)
        return len(doc["accessors"])-1

    part["indices"] = store(remap, "indices")
    part["attributes"] = {key: store(values[retained], key) for key, values in data.items()}
    # A material boundary avoids interpolating between unrelated UV islands.
    fitted = {"POSITION": vertices, "NORMAL": normal, "COLOR_0": field[:, :3],
              "JOINTS_0": joints, "WEIGHTS_0": weights}
    material, coords = _pbr_field(doc, binary, field[:, 3:])
    if coords is not None:
        fitted["TEXCOORD_0"] = coords
    doc["materials"].append(dict(name=socket + " surface", pbrMetallicRoughness=material))
    mesh["primitives"].append(dict(attributes={key: store(v, key) for key, v in fitted.items()},
                                   indices=store(tri, "indices"), material=len(doc["materials"])-1,
                                   extras={"fitted_hand": socket}))
    doc["buffers"][0]["byteLength"] = len(binary)
    return _pack_glb(doc, binary)
