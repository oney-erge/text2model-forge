"""Orthographic silhouette fitting for a native, unskinned Y-up GLB.

Solve smooth x(x,y) and z(z,y) displacements. Orthogonal views constrain
independent axes. Opposite views vote on the same axis. Unobserved dimensions
stay fixed. These measurements constrain the outline, never hidden concavities
or identity. Keep appearance, hand and pose checks separate.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from .appearance_audit import _first_hit
from .rig_import import _world_matrices
from .texture_regions import _source
from .timing import _accessor, _pack_glb

# World coordinate along image right and its sign. Front is the +Z camera.
_CAMERAS = {"front": (0, 1), "back": (0, -1), "right": (2, -1), "left": (2, 1)}
# One cell spans 1/12 of the body height. A bounded spline field keeps the
# solve coarser than fingers, UV seams and noise at the edge of a cutout.
_CELLS = 12
_MAX_MOTION = .04  # fraction of height per axis
_MAX_SLOPE = .3  # positive spatial derivative 1 + du/dx >= .7 everywhere
_MIN_IOU = .70  # coarse registration before geometry adjustment


@dataclass
class _View:
    axis: int
    sign: int
    mask: np.ndarray
    center: np.ndarray
    scale: float
    digest: str

    def silhouette(self, xyz, faces, double_sided):
        toward_camera = self.sign if self.axis == 0 else -self.sign
        view = xyz[:, [self.axis, 1, 2 - self.axis]] * [self.sign, 1, toward_camera]
        view -= (view.min(0) + view.max(0)) / 2
        if not double_sided:
            a, b, c = view[faces, :2].transpose(1, 0, 2)
            ab, ac = b - a, c - a
            faces = faces[ab[:, 0] * ac[:, 1] > ab[:, 1] * ac[:, 0]]
        if not len(faces):
            raise ValueError("camera sees no triangles")
        pixels = view[:, :2] * [self.scale, -self.scale] + self.center
        _, ids, _ = _first_hit(pixels, view[:, 2], faces, self.mask.shape)
        return ids >= 0

    def measure(self, observed):
        matched = np.count_nonzero(self.mask & observed)
        return float(matched / np.count_nonzero(self.mask | observed))

    def pixel_uncertainty(self):
        # Silhouette registration uses integer pixel centers. Up to the
        # one-pixel interior boundary can change under resampling alone.
        interior = self.mask.copy()
        for axis in (0, 1):
            interior &= np.roll(self.mask, -1, axis=axis) & np.roll(self.mask, 1, axis=axis)
        return 1 - np.count_nonzero(interior) / np.count_nonzero(self.mask)

    def mirrored_score(self, mask):
        cols = int(self.center[0] * 2) - np.arange(mask.shape[1])
        inside = (cols >= 0) & (cols < mask.shape[1])
        mirrored = np.zeros_like(mask)
        mirrored[:, inside] = mask[:, cols[inside]]
        return self.measure(mirrored)


def _cameras(views):
    result, seen = {}, set()
    for name in sorted(views):
        image = views[name]
        if image.width * image.height > 4096 ** 2 or "A" not in image.getbands():
            raise ValueError(f"{name}: need an alpha cutout within 4096² pixels")
        rgba = image.convert("RGBA")
        digest = hashlib.sha256(rgba.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"{name}: a duplicate or mirrored image cannot supply a new view")
        mirror = rgba.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        seen.update((digest, hashlib.sha256(mirror.tobytes()).hexdigest()))
        rgba.thumbnail((640, 640), Image.Resampling.LANCZOS)
        mask = np.asarray(rgba.getchannel("A")) >= 128
        y, x = np.where(mask)
        if (not len(y) or np.ptp(y) < 64 or np.ptp(x) < 8 or
                x.min() == 0 or y.min() == 0 or x.max() == mask.shape[1] - 1 or y.max() == mask.shape[0] - 1
                or not mask[y.min():y.max() + 1].any(axis=1).all()):
            raise ValueError(f"{name}: cropped, occluded or insufficient silhouette")
        center = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])
        result[name] = _View(*_CAMERAS[name], mask, center, float(np.ptp(y)), digest)
    return result


def _runs(row):
    edges = np.flatnonzero(np.diff(row, prepend=False, append=False)).reshape(-1, 2)
    return edges[edges[:, 1] - edges[:, 0] >= 3] - .5


def _observations(camera, rendered):
    # Keep boundaries only where source and target intervals overlap uniquely.
    # Drop splits/merges (e.g. an obscured hand), speckles and unmatched rows.
    controls = []
    for y in np.flatnonzero(rendered.any(axis=1) & camera.mask.any(axis=1)):
        start, end = _runs(rendered[y]), _runs(camera.mask[y])
        if not len(start) or not len(end):
            continue
        overlap = (np.minimum(start[:, None, 1], end[:, 1])
                   - np.maximum(start[:, None, 0], end[:, 0]))
        i, j = np.where((overlap > 0) & ((overlap > 0).sum(0) == 1)
                        & ((overlap > 0).sum(1)[:, None] == 1))
        for a, b, length in zip(start[i], end[j], overlap[i, j]):
            if length >= .5 * max(a[1] - a[0], b[1] - b[0]):
                controls.extend((camera.sign * (x - camera.center[0]), camera.center[1] - y,
                                 camera.sign * delta) for x, delta in zip(a, b - a))
    if len(controls) < camera.scale:
        raise ValueError("too few unambiguous scanlines to register the views")
    return np.asarray(controls) / camera.scale


def _basis(values, count):
    """Compact cardinal cubic B-spline values and analytic first derivatives."""
    t = values[:, None] * _CELLS + (count - 1) / 2 - np.arange(count)
    x = np.abs(t)
    inner = x < 1
    s = np.maximum(2 - x, 0.)
    value = np.where(inner, 4 - 6*x*x + 3*x**3, s**3) / 6
    slope = np.where(inner, -12*x + 9*x*x, -3*s*s) * np.sign(t) * _CELLS / 6
    return value, slope


def _field(points, observations):
    # Fit vector-valued geometry in units of height. Curvature regularization
    # discourages dents. The displacement prior anchors unsupported regions.
    nx = int(np.ceil(np.ptp(points[:, 0]) * _CELLS)) + 5
    ny = _CELLS + 5
    x, y, delta = np.concatenate(observations).T
    identity = np.eye(nx * ny)
    penalty = .02 * identity
    for axis in (0, 1):
        difference = np.diff(identity.reshape(nx, ny, -1), n=2, axis=axis).reshape(-1, nx*ny)
        penalty += difference.T @ difference
    # Iteratively reweighted least squares with a Huber transition at 0.5%
    # of body height. A few erroneous edges must not pull the entire mesh.
    solution = np.zeros(nx * ny)
    for iteration in range(4):
        lhs, rhs = penalty.copy(), np.zeros(nx * ny)
        for offset in range(0, len(x), 8192):
            sl = slice(offset, offset + 8192)
            bx, by = _basis(x[sl], nx)[0], _basis(y[sl], ny)[0]
            design = (bx[:, :, None] * by[:, None, :]).reshape(len(bx), -1)
            residual = np.abs(design @ solution - delta[sl])
            weights = .005 / np.maximum(residual, .005) if iteration else np.ones(len(residual))
            matrix = design.T * weights
            lhs += matrix @ design
            rhs += matrix @ delta[sl]
        solution = np.linalg.solve(lhs, rhs)
    grid = solution.reshape(nx, ny)
    # A spline derivative is a convex combination of control differences.
    # Project onto Lipschitz envelopes. A single steep interval should only
    # constrain its neighbourhood, never attenuate the entire displacement.
    x, y = np.indices(grid.shape).reshape(2, -1)
    distance = (np.abs(x - x[:, None]) + np.abs(y - y[:, None])) * (_MAX_SLOPE / _CELLS)
    lower = (grid.ravel() - distance).max(1)
    upper = (grid.ravel() + distance).min(1)
    grid = np.clip((lower + upper) / 2, -_MAX_MOTION, _MAX_MOTION).reshape(grid.shape)
    # Chunk the derivative evaluation independently of mesh size.
    result = np.empty((len(points), 3))
    for offset in range(0, len(points), 8192):
        sl = slice(offset, offset + 8192)
        a, da = _basis(points[sl, 0], nx)
        b, db = _basis(points[sl, 1], ny)
        ag = a @ grid
        result[sl] = np.column_stack(((ag * b).sum(1), ((da @ grid) * b).sum(1), (ag * db).sum(1)))
    return result


def _export(doc, blob, attrs, positions, jacobian, basis):
    binary = bytearray(blob)

    def store(name, array):
        data = np.asarray(array, dtype="<f4")
        doc["bufferViews"].append({
            "buffer": 0, "byteOffset": len(binary), "byteLength": data.nbytes, "target": 34962,
        })
        binary.extend(data.tobytes())
        attrs[name] = len(doc["accessors"])
        doc["accessors"].append({
            "bufferView": len(doc["bufferViews"]) - 1, "type": f"VEC{data.shape[1]}",
            "componentType": 5126, "count": len(data),
            "min": data.min(0).tolist(), "max": data.max(0).tolist(),
        })

    store("POSITION", positions)
    # Preserve seams and custom normals. Transport directions through J,
    # and covectors through its inverse transpose.
    for name, kind in (("NORMAL", "VEC3"), ("TANGENT", "VEC4")):
        if name not in attrs:
            continue
        data = _accessor(doc, blob, attrs[name], kind)
        if len(data) != len(positions):
            raise ValueError("surface attribute length mismatch")
        x, y, z = (data[:, :3] @ basis.T).T
        xx, xy, zz, zy = jacobian.T
        if name == "NORMAL":
            x, z = x / xx, z / zz
            y = y - xy*x - zy*z
        else:
            x, z = xx*x + xy*y, zz*z + zy*y
        vectors = np.column_stack((x, y, z)) @ basis
        data[:, :3] = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        store(name, data)
    doc["buffers"][0]["byteLength"] = len(binary)
    return _pack_glb(doc, binary)


@dataclass
class _Body:
    doc: dict
    blob: bytes
    attrs: dict
    positions: np.ndarray
    basis: np.ndarray
    height: float
    xyz: np.ndarray
    faces: np.ndarray
    double: bool


def _body(source):
    doc, blob, mesh, part, mat, _, _, uv, faces = _source(source, 0, 0)
    if (doc.get("skins") or doc.get("animations") or len(doc["meshes"]) != 1
            or len(mesh["primitives"]) != 1 or part.get("targets") or mat.get("alphaMode", "OPAQUE") != "OPAQUE"):
        raise ValueError("expected a single opaque unskinned native surface")
    parents, world = _world_matrices(doc["nodes"])
    if len(doc["scenes"]) != 1 or set(doc["scenes"][0]["nodes"]) != set(range(len(world))) - set(parents):
        raise ValueError("expected one scene with no hidden nodes")
    transform = next(world[i] for i, node in enumerate(doc["nodes"]) if node.get("mesh") == 0)
    rotation = transform[:3, :3]
    scale = np.linalg.norm(rotation[0])
    if np.linalg.det(rotation) <= 0 or not np.allclose(rotation @ rotation.T / scale**2, np.eye(3), atol=1e-6):
        raise ValueError("expected uniform scale and proper rotation")
    attrs = part["attributes"]
    positions = _accessor(doc, blob, attrs["POSITION"], "VEC3")
    basis = rotation / scale
    xyz = positions @ basis.T
    height = np.ptp(xyz[:, 1])
    if len(positions) != len(uv) or height <= 0 or np.ptp(xyz, axis=0).max() > 2 * height:
        raise ValueError("expected an upright textured body")
    xyz = (xyz - (xyz.min(0) + xyz.max(0)) / 2) / height
    return _Body(doc, blob, attrs, positions, basis, height, xyz, faces, mat.get("doubleSided", False))


def resolve_profile(source: bytes, image: Image.Image):
    """Classify one profile against the original mesh without changing any pixels.

    Compare two actual renderings, since a single-sided mesh can have holes.
    A profile with insufficient evidence must be corrected or regenerated.
    """
    view = _cameras({"right": image})["right"]
    body = _body(source)
    scores = {}
    for name in ("left", "right"):
        camera = replace(view, sign=_CAMERAS[name][1])
        scores[name] = camera.measure(camera.silhouette(body.xyz, body.faces, body.double))
    observed = max(scores, key=scores.get)
    if scores[observed] < _MIN_IOU:
        raise ValueError(f"profile does not register with either camera (IoU {scores})")
    margin = view.pixel_uncertainty()
    if abs(scores["left"] - scores["right"]) <= margin:
        raise ValueError(f"ambiguous side profile (IoU {scores}), supply a known camera")
    return observed, dict(
        observed=observed, iou=scores, minimum_margin=margin, rgba_sha256=view.digest,
        source_sha256=hashlib.sha256(source).hexdigest(), visual_approval=False,
    )


def fit_multiview(source: bytes, views: dict[str, Image.Image], *, evidence="reference"):
    """Return a GLB and diagnostics for calibrated RGBA views of the same pose.

    The front camera is +Z, right +X, back −Z and left −X. Scale is fixed
    by full silhouette height, translation by bounding box center. Only the
    native textured single-mesh reference path is supported. Synthetic controls
    must be labelled and cannot establish independent rear or depth evidence.
    """
    if evidence not in {"reference", "generated", "synthetic_control"}:
        raise ValueError("unknown view provenance")
    if len(views) < 2 or "front" not in views or not set(views) <= _CAMERAS.keys():
        raise ValueError("supply a front view and at least one of right, left or back")
    cameras = _cameras(views)
    body = _body(source)
    xyz, faces, double = body.xyz, body.faces, body.double
    reports = {}
    groups = {0: [], 2: []}
    for name, view in cameras.items():
        mask = view.silhouette(xyz, faces, double)
        score = view.measure(mask)
        error = view.pixel_uncertainty()
        opposite = view.mirrored_score(mask)
        if opposite > score + error:
            raise ValueError(f"{name}: silhouette fits the opposite camera better, check the view labels")
        if score < _MIN_IOU:
            raise ValueError(f"{name}: silhouette does not register (IoU {score:.3f}), check pose and camera")
        controls = _observations(view, mask)
        groups[view.axis].append(controls)
        reports[name] = dict(before_iou=score, after_iou=score, constraints=len(controls),
                             opposite_iou=opposite, pixel_uncertainty=error,
                             rgba_sha256=view.digest, size=list(views[name].size))

    displacement = np.zeros_like(xyz)
    jacobian = np.zeros((len(xyz), 4))
    jacobian[:, ::2] = 1.
    for axis, observations in groups.items():
        if not observations:
            continue
        group = {name: view for name, view in cameras.items() if view.axis == axis}
        if all(1 - reports[n]["before_iou"] <= reports[n]["pixel_uncertainty"] for n in group):
            continue
        field = _field(xyz[:, [axis, 1]], observations)
        # Rounding two silhouette edges to pixel centers gives one pixel of
        # uncertainty. Do not move an axis on subpixel evidence alone.
        if np.abs(field[:, 0]).max() * max(view.scale for view in group.values()) <= 1.:
            continue
        for step in (1., .5, .25):
            candidate = xyz.copy()
            candidate[:, axis] += field[:, 0] * step
            scores = {name: view.measure(view.silhouette(candidate, faces, double))
                      for name, view in group.items()}
            gains = [scores[name] - reports[name]["before_iou"] for name in group]
            if min(gains) >= 0 and max(gains) > 0:
                displacement[:, axis] = field[:, 0] * step
                jacobian[:, axis:axis+2] += field[:, 1:] * step
                for name, score in scores.items():
                    reports[name]["after_iou"] = score
                break

    result = source
    if displacement.any():
        new = (body.positions + body.height * displacement @ body.basis).astype("<f4")
        rounded = xyz + ((new - body.positions) @ body.basis.T) / body.height
        # Reject inversion of any resolved triangle in the serialized positions.
        def normals(points):
            a, b, c = points[faces].transpose(1, 0, 2)
            return np.cross(b - a, c - a)

        old, updated = normals(xyz), normals(rounded)
        if ((np.linalg.norm(old, axis=1) > 1e-12) & ((old * updated).sum(1) <= 0)).any():
            raise ValueError("multiview fit would invert a surface triangle")
        for name, view in cameras.items():
            measured = view.measure(view.silhouette(rounded, faces, double))
            if measured < reports[name]["before_iou"]:
                raise ValueError(f"{name}: exported silhouette regressed, keep original")
            reports[name]["after_iou"] = measured
        result = _export(body.doc, body.blob, body.attrs, new, jacobian, body.basis)

    return result, dict(
        status="unreviewed silhouette fit" if result != source else "unchanged",
        evidence=evidence, visual_approval=False, views=reports,
        source_sha256=hashlib.sha256(source).hexdigest(),
        sha256=hashlib.sha256(result).hexdigest(),
        max_motion_fraction_height=float(np.linalg.norm(displacement, axis=1).max()),
        min_determinant=float((jacobian[:, 0] * jacobian[:, 2]).min()),
    )
