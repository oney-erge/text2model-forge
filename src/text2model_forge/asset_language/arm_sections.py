"""Replay the same material points on two arm bindings in a moving bone frame."""
from __future__ import annotations

import hashlib

import numpy as np

from ..articulation.motion import clip_world, rest_world
from .cape_collision import _body_triangles
from .skin_strain import _affine, _pose
from .timing import _unpack_glb


def _body(data, rig):
    """The reference builder appends fitted hands and liners after the main skin."""
    doc, _ = _unpack_glb(data)
    node = next(n for n in doc["nodes"] if n.get("skin") == 0 and "mesh" in n)
    primitive = doc["meshes"][node["mesh"]]["primitives"][0]
    count = doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
    points, j, w, faces = _body_triangles(data, rig)
    return points[:count], j[:count], w[:count], faces[(faces < count).all(axis=1)]


def compare_arms(before, after, rig, clip, socket, *, samples=None, paired_clip=None):
    """Compare two aligned body GLBs on the same clock without generation.

    The first body primitive must preserve topology and the exact bind
    positions sampled in either metric. A change confined to unrelated
    cloth can be counted separately. Later liners and hands are excluded.
    """
    points, j, w, faces = _body(before, rig)
    target, new_j, new_w, triangles = _body(after, rig)
    if points.shape != target.shape or not np.array_equal(faces, triangles):
        raise ValueError("arm comparison needs the same ordered topology")
    report = measure(rig, clip, socket, points, faces, (j, w), (new_j, new_w),
                     samples=samples, target_points=target, paired_clip=paired_clip)
    report["changed_bind_vertices"] = int(np.any(points != target, axis=1).sum())
    report.update(scope="first aligned body primitive", before_sha256=hashlib.sha256(before).hexdigest(),
                  after_sha256=hashlib.sha256(after).hexdigest())
    return report


def measure(rig, clip, socket, points, faces, before, after, *, samples=None, target_points=None,
            paired_clip=None):
    """Measure width and signed area. Negative projection alone cannot prove inversion."""
    if socket not in {"hand_l", "hand_r"}:
        raise ValueError("arm sections require a hand socket")
    names = [j.joint_id for j in rig.joints]
    upper, lower, hand = [names.index(k+socket[-1]) for k in ("upper_arm_", "lower_arm_", "hand_")]
    bind = rest_world(rig)
    shoulder, elbow = bind[[upper, lower], :3, 3]
    axis = elbow-shoulder
    span = np.linalg.norm(axis)
    if span <= 1.e-8:
        return {"status": "unmeasurable", "reason": "zero-length upper arm"}
    axis /= span
    across = np.cross([0., 1., 0.], axis)
    if np.linalg.norm(across) < 1.e-6:
        across = np.cross([1., 0., 0.], axis)
    across /= np.linalg.norm(across)
    basis = np.column_stack([across, np.cross(axis, across)])

    # Sample source material once. A change in the candidate weights must
    # never move vertices into or out of the measurement itself.
    xyz = points[:, :3]
    delta = (xyz-shoulder)/span
    depth = delta@axis
    joints, weights = before
    ownership = (np.isin(joints, [upper,lower,hand])*weights).sum(axis=1)
    support = (ownership > .55) & (np.linalg.norm(delta@basis, axis=1) < .34)
    sections = {}
    for z in (.25, .35, .45, .55, .65):
        rows = np.flatnonzero(support & (abs(depth-z) < .055))
        if len(rows) >= 4:
            sections[z] = rows
    alpha = ((joints == upper)*weights).sum(axis=1)
    triangles = faces[alpha[faces].mean(axis=1) > .45]
    if not sections or not len(triangles):
        return {"status": "unmeasurable", "reason": "insufficient upper-arm support"}
    a, b, c = triangles.T
    normal = np.cross(xyz[b]-xyz[a], xyz[c]-xyz[a])
    area = np.linalg.norm(normal, axis=1)
    keep = area > .05*np.median(area)
    if not keep.any():
        return {"status": "unmeasurable", "reason": "degenerate arm surface"}
    normal = normal[keep]/area[keep, None]**2
    vertices = np.unique(np.concatenate([triangles[keep].ravel(), *sections.values()]))
    if target_points is not None and (target_points.shape != points.shape
                                      or not np.array_equal(points[vertices], target_points[vertices])):
        raise ValueError("the measured arm must have identical bind positions")
    a, b, c = np.searchsorted(vertices, triangles[keep]).T
    groups = [np.searchsorted(vertices, rows) for rows in sections.values()]
    local = xyz[vertices]

    def widths(transverse):
        return np.stack([np.ptp(np.quantile(transverse[g], [.02, .98], axis=0), axis=0)
                         for g in groups])

    rest = widths(local@basis)
    if rest.min() <= span*1.e-6:
        return {"status": "unmeasurable", "reason": "flat cross section"}
    times = np.arange(clip.frames) if samples is None else np.asarray(samples)
    if (times.ndim != 1 or not len(times) or times.dtype.kind not in "iu"
            or times.min() < 0 or times.max() >= clip.frames):
        raise ValueError("expected a nonempty selection of valid integer frame indices")
    def poses(motion):
        return clip_world(rig, motion)[times]

    world = poses(clip)
    current = world
    extra = {}
    if paired_clip is not None:
        if (paired_clip.fps != clip.fps or paired_clip.frames != clip.frames
                or paired_clip.joint_ids != clip.joint_ids):
            raise ValueError("paired motion needs the same joints and sampling clock")
        current = poses(paired_clip)
        relative = world[:, hand, :3, :3].transpose(0, 2, 1) @ current[:, hand, :3, :3]
        angle = np.arccos(((relative.trace(axis1=1, axis2=2)-1.)*.5).clip(-1., 1.))
        delta = np.linalg.norm(current[:, :, :3, 3]-world[:, :, :3, 3], axis=2)
        extra["motion_change"] = dict(
            max_elbow_mm=float(1000*delta[:, lower].max()),
            max_wrist_mm=float(1000*delta[:, hand].max()),
            max_wrist_deg=float(np.degrees(angle.max())),
        )

    def compare(binding, transforms):
        j, w = (v[vertices] for v in binding)
        ratios, areas = [], []
        for pose in transforms@np.linalg.inv(bind):
            placed = _pose(_affine(pose,j,w),local)
            in_arm = (placed-pose[upper, :3, 3])@pose[upper,:3,:3]
            ratios.append(widths(in_arm@basis)/rest)
            cross = np.cross(in_arm[b]-in_arm[a], in_arm[c]-in_arm[a])
            areas.append(np.mean(np.einsum("ij,ij->i", cross, normal) <= 0.))
        error = abs(np.asarray(ratios)-1.).mean(axis=(1,2))
        peak = error.argmax()
        return dict(mean_relative_width_error=float(error.mean()), peak_relative_width_error=float(error[peak]),
                    peak_width_frame=int(times[peak]), peak_width_ratios=ratios[peak].tolist(),
                    mean_nonpositive_projected_fraction=float(np.mean(areas)),
                    peak_nonpositive_projected_fraction=float(np.max(areas)))

    return dict(status="diagnostic", visual_approval=False, socket=socket, samples=times.tolist(),
                fps=float(clip.fps), axial_fractions=list(sections), vertices_per_section=list(map(len, groups)),
                width_quantiles=[.02,.98], bind_widths_m=rest.tolist(), faces=len(a),
                before=compare(before, world), after=compare(after, current), **extra)


def replay(before, after, phase=None, *, paired_motion=False):
    """Compare saved reference builds on their shared, timed motion."""
    import json

    from ..articulation.contracts import ArticulationSpec
    from ..articulation.motion import MotionClip

    bodies = []
    for folder in (before, after):
        data = (folder/"asset.glb").read_bytes()
        build = json.loads((folder/"build.json").read_bytes())
        if hashlib.sha256(data).hexdigest() != build["asset_sha256"]:
            raise ValueError("saved asset no longer matches build")
        bodies.append(data)
    required = ("rig.json", "program.json") if paired_motion else ("rig.json", "program.json", "motion.npz")
    for filename in required:
        if (before/filename).read_bytes() != (after/filename).read_bytes():
            raise ValueError(f"cannot compare arm bindings with different {filename}")
    rig = ArticulationSpec.model_validate_json((after/"rig.json").read_bytes())
    clip = MotionClip.load(before/"motion.npz")
    paired = MotionClip.load(after/"motion.npz") if paired_motion else None
    socket = json.loads((after/"weapon-weights.json").read_bytes())["socket"]
    samples = None
    if phase or paired_motion:
        intervals = json.loads((after/"motion.json").read_bytes())["phases"]
        if paired_motion:
            def clock(folder):
                rows = json.loads((folder/"motion.json").read_bytes())["phases"]
                return [(r["phase"], r["start_s"], r["end_s"]) for r in rows]
            if clock(before) != clock(after):
                raise ValueError("paired motion needs identical phase timing")
    if phase:
        segment = next((s for s in intervals if s["phase"] == phase), None)
        if not segment:
            raise ValueError("unknown body motion phase")
        times = np.arange(clip.frames)/clip.fps
        samples = np.flatnonzero((times >= segment["start_s"]-1.e-7) & (times <= segment["end_s"]+1.e-7))
    result = compare_arms(*bodies, rig, clip, socket, samples=samples, paired_clip=paired)
    if paired_motion:
        result.update(before_motion_sha256=hashlib.sha256((before/"motion.npz").read_bytes()).hexdigest(),
                      comparison="motion and weights together")
    result.update(phase=phase, motion_sha256=hashlib.sha256((after/"motion.npz").read_bytes()).hexdigest())
    return result


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Replay the arm deformation of two saved reference builds.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--phase", help="only sample the named body action")
    parser.add_argument("--paired-motion", action="store_true",
                        help="measure both timed performances instead of isolating binding changes")
    args = parser.parse_args()
    print(json.dumps(replay(args.before, args.after, args.phase, paired_motion=args.paired_motion),
                     indent=2, allow_nan=False))
