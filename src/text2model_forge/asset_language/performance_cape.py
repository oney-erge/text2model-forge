"""Simulate a shoulder cape on the delivered, retimed handling clip."""

from __future__ import annotations

import hashlib

import numpy as np

from ..articulation.behaviour import ClothBehaviour
from ..articulation.motion import matrix_to_quat, quat_slerp, quat_to_matrix, rest_world
from ..articulation.physics import build_soft_body, simulate_soft_bodies
from .cape_collision import contact_candidates
from .cape_contact import _overlap, _self_intersections
from .cape_exact import edge_strain, relax_garment_edges
from .cloth_export import _cape_mesh, _fit_neckline, _normals
from .controls import control
from .handling_audit import _matrices, _rigid, _skin, _world
from .material import linear_rgb
from .rig_import import BASIS
from .texture_regions import _array
from .timing import _read


def body_score(program):
    """The intermediate weapon replay has no garment yet. Keep all noncloth controls."""
    body = [t for t in program.tracks if not t.channel.startswith("cloth.")]
    return program if len(body) == len(program.tracks) else program.model_copy(update={"tracks": body})


def _node(clip, name):
    node, = [i for i, n in enumerate(clip.doc["nodes"]) if n.get("name") == name]
    return node


def _frame(clip, rig, times):
    """Read scene ancestry too, including navigation, before stepping in world space."""
    world = np.broadcast_to(np.eye(4), (len(times), len(rig.joints), 4, 4)).copy()
    for j, joint in enumerate(rig.joints):
        p, r = _world(clip, _node(clip, joint.joint_id), times)
        world[:, j, :3, 3] = p @ BASIS.T
        world[:, j, :3, :3] = BASIS @ r
    return world


def _wind(program, part, event, times, facing):
    """Turn local acceleration controls into world vectors on the retimed score."""
    active = (times-event["start"])/(event["end"]-event["start"])
    force = np.zeros((len(times), 3))
    for phase in program.motion_phases()[0]:
        a, b = phase.start_fraction, phase.end_fraction
        use = (active >= a) & (active <= b)
        t = (active[use]-a)/(b-a)
        for axis, channel in enumerate(("cloth.left", "cloth.back")):
            force[use, axis] = control(program, phase.name, part, channel, t, default=0.)
    return np.einsum("tij,tj->ti", facing, force)


def _surfaces(clip, times, chest):
    """Evaluate the animated skin in chest-relative coordinates in bounded batches.

    At fixed bind positions each vertex is linear in the joint matrices. Compile
    this linear map once, coalescing only exact UV duplicates. Morphing meshes
    use the same full blend-shape sampler as the handling contact audit.
    """
    for i, node in enumerate(clip.doc["nodes"]):
        if "skin" not in node or "mesh" not in node:
            continue
        bind = _matrices(clip, i, times)
        primitives = clip.doc["meshes"][node["mesh"]]["primitives"]
        rotation = BASIS.T @ chest[:, :3, :3]
        origin = chest[:, :3, 3] @ BASIS
        if any(p.get("targets") for p in primitives):
            for first in range(0, len(times), 12):
                window = slice(first, first+12)
                for posed, faces in _skin(clip, i, times[window], bind[window]):
                    yield i, first, (posed-origin[window, None]) @ rotation[window], faces
            continue
        for primitive in primitives:
            def attr(name, n):
                return _array(clip.doc, clip.blob, primitive["attributes"][name], n)
            vertices = attr("POSITION", 3)
            faces = _array(clip.doc, clip.blob, primitive["indices"], 1).reshape(-1, 3)
            joints, weights = attr("JOINTS_0", 4), attr("WEIGHTS_0", 4)
            _, keep, ids = np.unique(np.column_stack((vertices, joints, weights)), axis=0,
                                     return_index=True, return_inverse=True)
            faces = ids.reshape(-1)[faces]
            # Combine the four weighted homogeneous positions at their joint indices.
            matrix = np.zeros((len(keep), bind.shape[1], 4), np.float32)
            x = np.column_stack((vertices[keep], np.ones(len(keep))))
            rows = np.arange(len(keep))
            for col in range(4):
                matrix[rows, joints[keep, col]] += x*weights[keep, col, None]
            matrix = matrix.reshape(len(keep), -1)
            step = max(1, 1_000_000//len(keep))
            for first in range(0, len(times), step):
                window = slice(first, first+step)
                pose = bind[window].transpose(1, 3, 0, 2).reshape(matrix.shape[1], -1)
                placed = (matrix @ pose.astype(np.float32)).reshape(len(keep), -1, 3).transpose(1, 0, 2)
                yield i, first, (placed-origin[window, None]) @ rotation[window], faces


def _field(clip, times, chest, local, faces, pinned, span):
    """Posterior support as a function of distance down the garment."""
    bins = 64
    seam = local[pinned, 2].mean()
    step = np.ptp(local[:, 2])/bins
    field = np.zeros((len(times), bins+1))
    for _, first, surfaces, _ in _surfaces(clip, times, chest):
        for k, points in enumerate(surfaces, first):
            z = (seam-points[:, 2])/step
            mask = ((z > -1) & (z <= bins+1) & (points[:, 1] > 0)
                    & (abs(points[:, 0]) <= span))
            rows = np.clip(np.rint(z[mask]).astype(int), 0, bins)
            np.maximum.at(field[k], rows, points[mask, 1])
    # Cover the interior between adjacent garment vertices as well as the particles.
    pitch = np.ptp(local[faces, 2], axis=1).max()
    half = int(np.ceil(.5*pitch/step))
    field = np.lib.stride_tricks.sliding_window_view(
        np.pad(field, ((0, 0), (half, half)), mode="edge"), 2*half+1, axis=1).max(axis=2)
    # Spread a narrow protrusion across neighboring rows, using a bounded
    # slope so that a hanging sheet can clear it without a sharp crease.
    def envelope(data, slope):
        indices = np.arange(data.shape[1])*slope
        data = np.maximum.accumulate(data+indices, axis=1)-indices
        return np.maximum.accumulate((data-indices)[:, ::-1], axis=1)[:, ::-1]+indices
    field = envelope(field, .38*step)
    field = envelope(field.T, .025).T
    return field, step


def _projector(chest, profile, step, rest, pinned, margin):
    rotations = matrix_to_quat(chest[:, :3, :3])
    z0 = rest[pinned, 2].mean()
    drop = z0-rest[~pinned, 2]
    last = cache = None

    def project(points, free, frame, fraction):
        nonlocal last, cache
        if (frame, fraction) != last:
            r = quat_to_matrix(quat_slerp(rotations[frame], rotations[frame+1], fraction))
            p = (1-fraction)*chest[frame, :3, 3]+fraction*chest[frame+1, :3, 3]
            field = (1-fraction)*profile[frame]+fraction*profile[frame+1]
            cache = r, p, field
            last = frame, fraction
        r, p, field = cache
        x = (points[free]-p) @ r
        limit = np.interp((z0-x[:, 2])/step, np.arange(len(field)), field)
        x[:, 1] = np.maximum(limit+margin, x[:, 1])
        x[:, 2] = np.minimum(x[:, 2], z0-.45*drop)
        points[free] = x @ r.T+p
        points[free, 2] = np.maximum(points[free, 2], margin)
        return points
    return project


def _simulate(clip, program, rig, report, part):
    rest = rest_world(rig)
    lookup = {j.joint_id: i for i, j in enumerate(rig.joints)}
    if part.socket != "chest" or any(k not in lookup for k in ("chest", "upper_arm_l", "upper_arm_r")):
        raise ValueError("cape requires a chest socket and both upper arm joints")
    pin = lookup[part.socket]
    shoulders = rest[[lookup["upper_arm_l"], lookup["upper_arm_r"]], :3, 3]
    body, topology = [], []
    count = 0
    for node in clip.doc["nodes"]:
        if node.get("skin") != 0 or "mesh" not in node:
            continue
        for primitive in clip.doc["meshes"][node["mesh"]]["primitives"]:
            xyz = _array(clip.doc, clip.blob, primitive["attributes"]["POSITION"], 3) @ BASIS.T
            body.append(xyz)
            topology.append(count+_array(clip.doc, clip.blob, primitive["indices"], 1).reshape(-1, 3))
            count += len(xyz)
    body = np.concatenate(body)
    height = float(np.ptp(body[:, 2]))
    vertices, faces, pinned = _cape_mesh(body, shoulders, rows=12, columns=10)
    collar = _fit_neckline(vertices, pinned, shoulders, body[np.vstack(topology)])
    duration = report["seconds"]
    steps = int(np.ceil(duration*30))
    times = np.linspace(0., duration, steps+1)
    world = _frame(clip, rig, times)
    chest = world[:, pin]
    local = (vertices-rest[pin, :3, 3]) @ rest[pin, :3, :3]
    profile, cell = _field(clip, times, chest, local, faces, pinned, np.ptp(shoulders[:, 0]))
    margin = .005*height
    collar["socket"] = part.socket
    cloth = ClothBehaviour(pin_joint_ids=[part.socket], stretch=.003, bend=.15, damping=.12)
    soft = build_soft_body(part.id, cloth, vertices, faces, np.ones(len(vertices), bool), pinned, rig, rest)
    project = _projector(chest, profile, cell, local, pinned, margin)
    substeps = 5
    clock = np.linspace(0., duration, steps*substeps+1)
    event, = [e for e in report["events"] if e["phase"] == "perform"]
    root = next(j.joint_id for j in rig.joints if not j.parent_id)
    index = _node(clip, root)
    basis = next(i for i, n in enumerate(clip.doc["nodes"]) if index in n.get("children", []))
    forces = _wind(program, part.id, event, clock, BASIS @ _world(clip, basis, clock)[1])
    result = simulate_soft_bodies([soft], world, rest, steps/duration, substeps=substeps, iterations=6,
                                  tether_slack=.005, external_acceleration={part.id: forces},
                                  surface_projectors={part.id: project})[part.id]
    positions = (result-chest[:, None, :3, 3]) @ chest[:, :3, :3]
    # A constraint satisfied at consecutive keys can collapse halfway through
    # a blend. Project these continuous segment minima as well as key lengths.
    positions = relax_garment_edges(positions, local, faces, pinned)
    strain = edge_strain(positions, soft.edges, soft.edge_length)
    return times, positions, local, faces, soft, dict(
        collar=collar, max_stretch_fraction=float(strain.max()),
        strain_p99=float(np.quantile(strain, .99)),
        peak_wind_m_s2=float(np.linalg.norm(forces, axis=-1).max()),
        hem_span_m=np.ptp(positions[:, -int(pinned.sum()):].mean(axis=1), axis=0).tolist(),
        min_world_z_m=float(result[:, :, 2].min()))


def _channels(poses, faces, tolerance):
    """Fit linear shape modes to the simulation, keeping all weights in [0, 1].

    Each signed mode is a pair of opposing glTF targets. A zero-weight import
    shows the first solved drape, and every original simulated time is kept.
    """
    normals = np.stack([_normals(p, faces) for p in poses])
    features = np.concatenate((poses-poses[0], .01*(normals-normals[0])), axis=2)
    data = features.reshape(len(poses), -1)
    u, singular, modes = np.linalg.svd(data, full_matrices=False)
    scores = u*singular
    residual = features.copy()
    for rank in range(1, len(singular)+1):
        residual -= (scores[:, rank-1, None]*modes[rank-1]).reshape(residual.shape)
        if np.max(np.linalg.norm(residual, axis=2)) <= tolerance:
            break
    if 2*rank >= len(poses):
        return features, np.eye(len(poses))
    scale = np.maximum(1.e-15, np.abs(scores[:, :rank]).max(axis=0))
    signed = scores[:, :rank]/scale
    targets = (scale[:, None]*modes[:rank]).reshape(rank, *features.shape[1:])
    return np.concatenate((targets, -targets)), np.maximum(0., np.column_stack((signed, -signed)))


def _intersects(cape, points, faces):
    for indices, body in contact_candidates(cape, points, faces):
        if _overlap(cape[indices], body).any():
            return True
    return False


def sample_cape(clip, node, samples):
    """Decode a delivered garment independently of its simulation or compression."""
    if (node, "weights") not in clip.tracks or "scale" in clip.doc["nodes"][node]:
        raise ValueError("expected an unscaled cape with animated weights")
    mesh = clip.doc["meshes"][clip.doc["nodes"][node]["mesh"]]
    primitive, = mesh["primitives"]
    def array(index, width=3):
        return _array(clip.doc, clip.blob, index, width)
    faces = array(primitive["indices"], 1).reshape(-1, 3)
    base = array(primitive["attributes"]["POSITION"])
    targets = np.stack([array(d["POSITION"]) for d in primitive["targets"]])
    weights = clip.sample(node, "weights", samples, ())
    posed = base+(weights @ targets.reshape(len(targets), -1)).reshape(len(samples), -1, 3)
    if not np.isfinite(posed).all():
        raise ValueError("invalid cape geometry in delivered GLB")
    return posed, faces


def _review(source, program, part, soft, expected, times):
    """Validate decoded key poses and their LINEAR midpoints against the baked scene."""
    clip = _read(source, program.asset)
    node = _node(clip, part.id)
    keys = clip.times[clip.tracks[node, "weights"][0]]
    if not np.array_equal(keys, times.astype(np.float32)):
        raise ValueError("delivered cape keys differ from simulation clock")
    samples = np.empty(2*len(keys)-1)
    samples[::2] = keys
    samples[1::2] = (samples[:-1:2]+samples[2::2])*.5
    posed, faces = sample_cape(clip, node, samples)
    center, r = _world(clip, node, samples)
    chest = np.broadcast_to(np.eye(4), (len(samples), 4, 4)).copy()
    chest[:, :3, 3], chest[:, :3, :3] = center @ BASIS.T, BASIS @ r
    triangles = posed[:, faces]
    findings = {}
    def record(i, label):
        findings.setdefault(label, set()).add(i)
    for i, first, surfaces, topology in _surfaces(clip, samples, chest):
        for k, surface in enumerate(surfaces, first):
            if _intersects(triangles[k], surface, topology):
                record(k, clip.doc["nodes"][i].get("name", str(i)))
    for index, obj in enumerate(clip.doc["nodes"]):
        if index == node or "mesh" not in obj or "skin" in obj:
            continue
        points, _ = _rigid(clip, index)
        vertices, ids = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
        prop_faces = ids.reshape(-1, 3)
        p, rot = _world(clip, index, samples)
        for k, surface in enumerate(triangles):
            local = (vertices @ rot[k].T+p[k]-center[k]) @ r[k]
            if _intersects(surface, local, prop_faces):
                record(k, obj.get("name", str(index)))
    for k, surface in enumerate(triangles):
        if _self_intersections(surface, faces):
            record(k, "self")
    error = np.linalg.norm(posed[::2]-expected, axis=-1).max()
    anchor = np.linalg.norm(posed[:, soft.pinned]-expected[:1, soft.pinned], axis=-1).max()
    strain = edge_strain(posed[::2], soft.edges, soft.edge_length)
    height = (posed @ r.transpose(0, 2, 1)+center[:, None])[:, :, 1].min()
    passed = not findings and error < .001 and anchor < .001 and strain.max() <= .2 and height >= 0.
    return dict(samples=len(samples), fps=float((len(samples)-1)/samples[-1]),
                max_pin_gap_m=float(anchor), max_position_error_m=float(error),
                max_stretch_fraction=float(strain.max()), min_height_m=float(height),
                intersections={name:dict(count=len(ids), first_s=float(samples[min(ids)]))
                               for name,ids in findings.items()}, passed=bool(passed))


def bake_performance_cape(source, program, rig, report, *, part_id):
    """Add an independently driven garment after handling clocks and navigation are final."""
    from .cloth_export import _append_cape

    clip = _read(source, program.asset)
    part, = [p for p in program.parts if p.id == part_id and p.kind == "cloth"]
    color = linear_rgb(part.paint)
    if any(n.get("name") == part.id for n in clip.doc["nodes"]):
        raise ValueError("duplicate cape node")
    if abs(clip.grid[-1]-report["seconds"]) > 1.e-5:
        raise ValueError("cape must use the delivered handling clock")
    times, poses, _, faces, soft, details = _simulate(clip, program, rig, report, part)
    targets, weights = _channels(poses, faces, .0005)
    deltas = ((row[:, :3], row[:, 3:]*100) for row in targets)
    result = _append_cape(clip, part.id, color, _node(clip, part.socket), poses[0],
                          faces, times, deltas, weights, program=program)
    review = _review(result, program, part, soft, poses, times)
    details.update(part=part.id, socket=part.socket, paint=part.paint, sha256=hashlib.sha256(result).hexdigest(),
                   vertices=len(poses[0]), triangles=len(faces), frames=len(times), morph_targets=len(targets),
                   contact=review, passed=review["passed"], visual_approval=False)
    return result, details
