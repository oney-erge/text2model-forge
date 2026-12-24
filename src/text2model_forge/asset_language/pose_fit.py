"""Fit an aligned humanoid rig from observed 2D pose landmarks and reconstructed depth."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import trimesh

from ..articulation.skeletons import fit_template, template
from .body_frame import sternum
from .rig_import import BASIS


def _ray_depth(vertices, faces, x, z):
    triangles = vertices[faces]
    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    determinant = a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]
    dx, dz = x - triangles[:, 0, 0], z - triangles[:, 0, 2]
    valid = abs(determinant) > 1e-10
    u = np.divide(
        dx * b[:, 2] - dz * b[:, 0], determinant, out=np.zeros_like(dx), where=valid
    )
    v = np.divide(
        a[:, 0] * dz - a[:, 2] * dx, determinant, out=np.zeros_like(dx), where=valid
    )
    hits = np.sort(
        (triangles[:, 0, 1] + u * a[:, 1] + v * b[:, 1])[
            valid & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.000001)
        ]
    )
    return hits[np.r_[True, np.diff(hits) > 1e-5]] if len(hits) else hits


def _joint_depth(hits, prior):
    """Use the body cavity for thin paired walls, a solid interval otherwise."""
    low, high = hits[0], hits[-1]
    method = "outer_envelope"
    if len(hits) % 2 == 0:
        intervals = hits.reshape(-1, 2)
        thickness = np.diff(intervals, axis=1).sum()
        if len(intervals) > 1 and thickness < 0.25 * (high - low):
            # Double surfaces are common after D2 remeshing. Snapping to an
            # individual wall puts the joint inside the plate, outside the body.
            method = "shell_envelope"
        else:
            low, high = min(intervals, key=lambda pair: abs(np.clip(prior, *pair) - prior))
            method = "solid_interval"
    center = (low + high) / 2
    # The 2D detector's absolute depth prior is uncertain. Preserve its direction
    # but let measured geometry dominate even at the extremities of the body.
    return center + 0.2 * (np.clip(prior, low, high) - center), method


def fit_pose(source: bytes, image, points, world_points):
    """Map a registered front photograph's pose to an orthographic reconstruction.

    The image and mesh need a matching silhouette and a known upright, front-facing
    camera. Depth is bounded by ray intersections, with a relative 3D pose prior.
    """
    mesh = trimesh.load(
        io.BytesIO(source), file_type="glb", force="mesh", process=False
    )
    vertices = np.asarray(mesh.vertices) @ BASIS.T
    faces = np.asarray(mesh.faces)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    height = high[2] - low[2]
    pixels = np.asarray(image.convert("RGBA"))
    rows, cols = np.where(pixels[:, :, 3] >= 128)
    if len(points) != 33 or len(world_points) != 33 or not len(rows) or height <= 0:
        raise ValueError("expected an isolated humanoid and 33 pose landmarks")
    scale = height / (rows.max() - rows.min())
    used = [7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    coordinates = {}
    observed = {}
    priors = np.array([float(world_points[i]["z"]) for i in used])
    vertical = np.array([float(world_points[i]["y"]) for i in used])
    projected_z = np.array(
        [
            high[2] - (float(points[i]["y"]) * image.height - rows.min()) * scale
            for i in used
        ]
    )
    depth_scale = abs(float(np.polyfit(vertical, projected_z, 1)[0]))
    if not 0.1 < depth_scale < 10:
        raise ValueError("inconsistent world and image pose scales")
    depths = {}
    for i in used:
        p = points[i]
        if float(p.get("visibility", 0.0)) < 0.5:
            raise ValueError(f"uncertain required pose landmark {i}")
        x = (low[0] + high[0]) / 2 + (
            float(p["x"]) * image.width - (cols.min() + cols.max()) / 2
        ) * scale
        z = high[2] - (float(p["y"]) * image.height - rows.min()) * scale
        hits = _ray_depth(vertices, faces, x, z)
        if len(hits) < 2:
            raise ValueError(f"pose landmark {i} has no measured interior")
        # First and last intersections bound the reconstructed shape. The prior
        # prevents a wide cape or other posterior surface from defining its center.
        depths[i] = hits
        coordinates[i] = np.array([x, 0.0, z])
    offset = float(
        np.median(
            [
                (depths[i][0] + depths[i][-1]) / 2 - prior * depth_scale
                for i, prior in zip(used, priors)
            ]
        )
    )
    for i, prior in zip(used, priors):
        hits = depths[i]
        nearest, method = _joint_depth(hits, prior * depth_scale + offset)
        coordinates[i][1] = nearest
        observed[str(i)] = {
            "point": coordinates[i].tolist(),
            "depth_hits": hits.tolist(),
            "depth_method": method,
            "visibility": float(points[i]["visibility"]),
        }
    pelvis = (coordinates[23] + coordinates[24]) / 2
    shoulders = (coordinates[11] + coordinates[12]) / 2
    head = (coordinates[7] + coordinates[8]) / 2
    landmark = {
        "pelvis": pelvis,
        "spine_01": pelvis + 0.3 * (shoulders - pelvis),
        "spine_02": pelvis + 0.6 * (shoulders - pelvis),
        "chest": sternum(pelvis, shoulders),
        "neck": shoulders + 0.35 * (head - shoulders),
        "head": head,
    }
    for side, joints in (
        ("l", (11, 13, 15, 23, 25, 27)),
        ("r", (12, 14, 16, 24, 26, 28)),
    ):
        shoulder, elbow, wrist, hip, knee, ankle = [coordinates[i] for i in joints]
        landmark.update(
            {
                f"clavicle_{side}": (shoulders + shoulder) / 2,
                f"upper_arm_{side}": shoulder,
                f"lower_arm_{side}": elbow,
                f"hand_{side}": wrist,
                f"thigh_{side}": hip,
                f"calf_{side}": knee,
                f"foot_{side}": ankle,
            }
        )
    if landmark["upper_arm_l"][0] <= landmark["upper_arm_r"][0]:
        raise ValueError(
            "detected person does not match the front-view side convention"
        )
    spec, _ = fit_template(
        template("humanoid", "L1"),
        landmark,
        source_sha256=hashlib.sha256(source).hexdigest(),
        family="humanoid",
        level="L1",
        confidences={name: 0.65 for name in landmark},
    )
    return spec, {
        "status": "unreviewed measured humanoid fit",
        "observed": observed,
        "world_depth_scale": depth_scale,
        "world_depth_offset_m": offset,
        "height_m": height,
        "joint_count": len(spec.joints),
    }
