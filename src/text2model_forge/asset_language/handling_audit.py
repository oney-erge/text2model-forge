"""Check the baked opening, closure, release and fall against the rendered meshes."""

from __future__ import annotations

import hashlib

import numpy as np

from ..articulation.motion import matrix_to_quat
from .cape_contact import _overlap
from .drop_motion import _floor_lift
from .finger_pose import _layout
from .hand_contact import _depth, _inspect, _same_side
from .handling import _world
from .texture_regions import _array
from .timing import _read


def _order(tri):
    # Morton order keeps spatial neighbors together in the hierarchy.
    p = tri.mean(axis=1)
    q = ((p-p.min(axis=0)) * (1023/np.maximum(1.e-12, np.ptp(p, axis=0)))).astype(np.int64)
    code = np.zeros(len(q), dtype=np.int64)
    for d in range(3):
        for n in range(10):
            code |= ((q[:, d] >> n) & 1) << (3*n+d)
    return np.argsort(code)


class _Tree:
    """Bottom-up AABB tree over actual triangles with reusable leaf order."""

    def __init__(self, triangles, order, bounds=None):
        self.triangles = triangles[order]
        p, q, r = self.triangles.transpose(1, 0, 2)
        low = np.minimum(p, np.minimum(q, r))
        high = np.maximum(p, np.maximum(q, r))
        if bounds is not None:
            low, high = bounds[0][order], bounds[1][order]
        self.bounds = [(low, high)]
        while len(low) > 1:
            if len(low) % 2:
                low, high = np.vstack([low, low[-1]]), np.vstack([high, high[-1]])
            low = np.minimum(low[::2], low[1::2])
            high = np.maximum(high[::2], high[1::2])
            self.bounds.append((low, high))


def _candidate_pairs(left, right):
    """Traverse two AABB hierarchies, returning all overlapping leaf pairs."""
    a = b = np.array([0])
    u, v = len(left.bounds)-1, len(right.bounds)-1
    while True:
        lo, hi = left.bounds[u]
        low, high = right.bounds[v]
        mask = np.all((lo[a] <= high[b]) & (hi[a] >= low[b]), axis=1)
        if not mask.any():
            return np.empty(0, dtype=int), np.empty(0, dtype=int)
        a, b = a[mask], b[mask]
        if u == v == 0:
            break
        if u >= v:
            u -= 1
            a, b = np.r_[2*a, 2*a+1], np.r_[b, b]
            valid = a < len(left.bounds[u][0])
            a, b = a[valid], b[valid]
        else:
            v -= 1
            a, b = np.r_[a, a], np.r_[2*b, 2*b+1]
            valid = b < len(right.bounds[v][0])
            a, b = a[valid], b[valid]
    return a, b


def _collisions(left, right):
    """Return weapon face indices and SAT separation for actual intersecting pairs."""
    a, b = _candidate_pairs(left, right)
    hits, depths = [], []
    for start in range(0, len(a), 4096):
        i, j = a[start:start+4096], b[start:start+4096]
        p, q = left.triangles[i], right.triangles[j]
        close = ~(_same_side(p, q) | _same_side(q, p))
        if close.any():
            hit = close.copy()
            hit[close] = _overlap(p[close], q[close])
            if hit.any():
                hits.extend(i[hit])
                depths.extend(_depth(p[hit], q[hit]))
    return np.asarray(hits, dtype=int), np.asarray(depths)


def _matrices(clip, node, times):
    skin = clip.doc["skins"][clip.doc["nodes"][node]["skin"]]
    inverse = _array(clip.doc, clip.blob, skin["inverseBindMatrices"], 16).reshape(-1, 4, 4)
    matrices = np.broadcast_to(np.eye(4), (len(times), len(inverse), 4, 4)).copy()
    for i, index in enumerate(skin["joints"]):
        p, r = _world(clip, index, times)
        matrices[:, i, :3, :3] = r
        matrices[:, i, :3, 3] = p
    return (matrices @ inverse.transpose(0, 2, 1))[:, :, :3]


def _skin(clip, node, times, transforms, sampled=None):
    doc, blob = clip.doc, clip.blob
    mesh = doc["meshes"][doc["nodes"][node]["mesh"]]
    for index, p in enumerate(mesh["primitives"]):
        attrs = p["attributes"]
        points = _array(doc, blob, attrs["POSITION"], 3)
        joints = _array(doc, blob, attrs["JOINTS_0"], 4)
        weights = _array(doc, blob, attrs["WEIGHTS_0"], 4)
        tri = _array(doc, blob, p["indices"], 1).reshape(-1, 3)
        xyz = np.broadcast_to(points.astype(float), (len(times), len(points), 3)).copy()
        targets = p.get("targets", [])
        if targets:
            controls = clip.sample(node, "weights", times, tuple(mesh.get("weights", [0.]*len(targets))))
            for k in np.flatnonzero(np.any(controls != 0, axis=0)):
                active = controls[:, k] != 0
                delta = _array(doc, blob, targets[k]["POSITION"], 3)
                xyz[active] += delta*controls[active, k, None, None]
        if sampled is not None and index == sampled["primitive_index"]:
            xyz += sampled["deltas"][-1]
        placed = np.zeros_like(xyz)
        for joint in np.unique(joints):
            w = np.sum(weights*(joints == joint), axis=1)
            used = np.flatnonzero(w > 0)
            m = transforms[:, joint]
            placed[:, used] += ((xyz[:, used] @ m[:, :, :3].transpose(0, 2, 1))
                                + m[:, None, :, 3]) * w[used, None]
        if not np.isfinite(placed).all():
            raise ValueError("invalid skinned handling surface")
        yield placed, tri


def _rigid(clip, index):
    doc, blob = clip.doc, clip.blob
    node = doc["nodes"][index]
    xyz, labels = [], []
    for p in doc["meshes"][node["mesh"]]["primitives"]:
        vertices = _array(doc, blob, p["attributes"]["POSITION"], 3)
        tri = _array(doc, blob, p["indices"], 1).reshape(-1, 3)
        xyz.append(vertices[tri]*node.get("scale", [1.]*3))
        name = doc["materials"][p["material"]].get("name", "prop") if "material" in p else "prop"
        labels.extend([name]*len(tri))
    return np.concatenate(xyz), np.asarray(labels)


def release_probe(clip, parent, sampled, prop):
    """Build static collision geometry from the fully opened last held pose."""
    times = np.array([clip.grid[-1]])
    trans = _matrices(clip, parent, times)
    surfaces = []
    for points, tri in _skin(clip, parent, times, trans, sampled):
        xyz = points[0][tri]
        surfaces.append(_Tree(xyz, _order(xyz)))
    prop_tri, _ = _rigid(clip, prop)
    return _Probe(prop_tri, surfaces)


class _Probe:
    def __init__(self, triangles, surfaces):
        self.triangles = triangles
        self.order = _order(triangles)
        self.surfaces = surfaces

    def __call__(self, p, r):
        tree = _Tree(self.triangles @ r.T + p, self.order)
        for surface in self.surfaces:
            _, depth = _collisions(tree, surface)
            if np.any(depth > 1.e-6):
                return True
        return False


def _clearance_frames(count, intersects):
    """Largest overlap with finger opening safe at every half-frame.

    Obstacles need not clear monotonically. An opposing thumb and one
    delayed finger can make an earlier or a later exit collide.
    """
    tested = 0
    for advance in range(count, 0, -1):
        for elapsed in range(1, 2*advance+1):
            tested += 1
            if intersects(2*(count-advance)+elapsed, elapsed):
                break
        else:
            return advance, tested
    return 0, tested


def release_window(clip, hand, prop, opening, positions, quats, fps):
    """Find the earliest unobstructed launch on the articulated, decoded hand."""
    from functools import lru_cache
    from ..articulation.motion import quat_slerp, quat_to_matrix

    count = min(len(positions)-1, int(np.ceil((opening["end"]-opening["start"])*fps-1.e-8))-1)
    times = opening["end"] + np.arange(-2*count, 1)/(2*fps)
    shape, _ = _rigid(clip, prop)
    order = _order(shape)
    # Bounded working set for long, slow releases. Decode both joints
    # and residual shapes only after their actual glTF sampling is known.
    @lru_cache(maxsize=2)
    def block(i):
        t = times[i*32:(i+1)*32]
        (points, tri), = _skin(clip, hand, t, _matrices(clip, hand, t))
        return points, tri

    points, tri = block(0)
    hand_order = _order(points[0][tri])

    @lru_cache(maxsize=16)
    def palm(i):
        x, faces = block(i//32)
        return _Tree(x[i%32][faces], hand_order)

    @lru_cache(maxsize=96)
    def weapon(j):
        i, odd = divmod(j, 2)
        p = .5*(positions[i]+positions[i+odd])
        r = quat_to_matrix(quat_slerp(quats[i], quats[i+odd], .5))
        return _Tree(shape @ r.T + p, order)

    def blocked(i, j):
        _, depth = _collisions(weapon(j), palm(i))
        return np.any(depth > 1.e-6)

    advance, samples = _clearance_frames(count, blocked)
    return dict(detach_s=opening["end"]-advance/fps, overlap_s=advance/fps,
                clearance_hz=2*fps, clearance_samples=samples, policy="first_clear")


def _record(findings, t, moving, names, targets):
    for surface, tree in targets:
        ids, depth = _collisions(moving, tree)
        overlap = depth > 1.e-6
        ids, depth = ids[overlap], depth[overlap]
        if not len(ids):
            continue
        for part in np.unique(names[ids]):
            group = depth[names[ids] == part]
            findings.append(dict(time_s=float(t), part=str(part), surface=surface,
                                 pairs=len(group), max_separation_m=float(group.max())))


def verify(source: bytes, report: dict, *, fps=60) -> dict:
    """Sample the approach, grip and release, excluding the original performance."""
    digest = hashlib.sha256(source).hexdigest()
    if digest != report.get("asset_sha256", digest):
        raise ValueError("handling receipt does not match baked asset")
    clip = _read(source, report["asset"])
    nodes = clip.doc["nodes"]
    weapon, = [i for i, n in enumerate(nodes) if n.get("name") == report["part"]]
    hand, = [i for i, n in enumerate(nodes) if n.get("name") == "articulated_hand"]
    body = [i for i, n in enumerate(nodes) if i != hand and n.get("skin") == 0]
    finger_joints = [i for i in clip.doc["skins"][nodes[hand]["skin"]]["joints"]
                     if nodes[i].get("name", "").startswith("finger_")]
    events = {e["phase"]: e for e in report["events"]}
    start, end = events["perform"]["start"], events["perform"]["end"]
    release, finish = events["drop"]["start"], events["drop"]["end"]
    drop = report.get("drop", {})
    detach = drop.get("detach_s", release)
    if not end < detach <= release:
        raise ValueError("prop must separate during the opening interval")
    prop, labels = _rigid(clip, weapon)
    rack_frames = 0
    if "retract" in events:
        stand, = [i for i, n in enumerate(nodes) if n.get("name") == "presentation_rack"]
        rack, finishes = _rigid(clip, stand)
        rack_order = _order(rack)
        finishes = finishes[rack_order]
    prop_order = _order(prop)
    names = labels[prop_order]
    if not body or not 0 < start < end < release < finish or not 1 <= fps <= 240:
        raise ValueError("invalid handling intervals, sample rate or actor")
    # The moving boot is allowed to start at rack retraction. Reject other
    # early motion rather than auditing a frozen pose against a moving actor.
    depart = events.get("retract", events["perform"])["start"]
    stepping = False
    for (node, channel), (track, values, _) in clip.tracks.items():
        if node in finger_joints or (node not in body and node not in clip.doc["skins"][0]["joints"]):
            continue
        keys = clip.times[track]
        if np.ptp(values, axis=0).max() <= 1.e-7:
            continue
        if (keys > end+1.e-6).any():
            raise ValueError("body moves during release")
        if (keys < start-1.e-6).any():
            if ((keys < depart-1.e-6).any() or channel != "rotation"
                    or not nodes[node].get("name", "").startswith(("thigh_", "calf_", "foot_"))):
                raise ValueError("non-leg motion during stance entry")
            stepping = True
    # Use the actual recorded fall keys. A renderer interpolates the geometry
    # between keys along a quaternion arc, which can dip below a clear chord.
    fall_keys = clip.times[clip.tracks[weapon, "translation"][0]]
    fall_times = fall_keys[fall_keys >= detach-1.e-6]
    if len(fall_times) < 2:
        raise ValueError("missing baked fall interval")
    centers, orientations = _world(clip, weapon, fall_times)
    _, lift = _floor_lift(np.unique(prop.reshape(-1, 3), axis=0), centers, matrix_to_quat(orientations))
    floor_bound = float(lift.max())
    tip_motion = {}
    digit_contact = {}
    findings = []
    step_heights = []
    checked = 0
    for before in [True, False]:
        t0, t1 = (0., start) if before else (end, finish)
        times = np.linspace(t0, t1, 1+int(np.ceil((t1-t0)*fps)))
        if not before:
            overlap = int(round((release-detach)*drop.get("clearance_hz", 0)))
            times = np.unique(np.r_[times, np.linspace(detach, release, overlap+1), release])
        if stepping and before:
            times = np.unique(np.r_[times, depart])
        trans = _matrices(clip, body[0], times)
        hand_trans = trans if nodes[hand]["skin"] == 0 else _matrices(clip, hand, times)
        body_tri = np.vstack([xyz[0][tri] for node in body
                              for xyz, tri in _skin(clip, node, times[:1], trans[:1])])
        body_order = _order(body_tri)
        body_tree = _Tree(body_tri, body_order)
        (points, tri), = _skin(clip, hand, times, hand_trans)
        layout, _ = _layout(points.shape[1], tri)
        tips = [np.flatnonzero(layout[:, 0] == d)[-1] for d in range(1, 6)]
        gesture = "grip" if before else "release"
        if finger_joints:
            # Test the decoded combination of bone rotations and corrective
            # morphs. The continuous target alone cannot certify this blend.
            phase = events[gesture]
            mask = (times >= phase["start"]-1.e-6) & (times <= phase["end"]+1.e-6)
            digit_contact[gesture] = _inspect(points[mask], tri, times[mask])
        travel = np.linalg.norm(points[-1, tips] - points[0, tips], axis=1)
        tip_motion[gesture] = travel.tolist()
        hand_order = _order(points[0][tri])
        p, r = _world(clip, weapon, times)
        if before and "retract" in events:
            rack_p, rack_r = _world(clip, stand, times)
        for i, t in enumerate(times):
            prop_tree = _Tree(prop @ r[i].T + p[i], prop_order)
            hand_tree = _Tree(points[i][tri], hand_order)
            if before and stepping and t >= depart:
                body_tri = np.vstack([xyz[0][faces] for node in body
                                      for xyz, faces in _skin(clip, node, times[i:i+1], trans[i:i+1])])
                body_tree = _Tree(body_tri, body_order)
                step_heights.append(float(body_tri[:, :, 1].min()))
            targets = [("hand", hand_tree), ("body", body_tree)]
            _record(findings, t, prop_tree, names, targets)
            if before and "retract" in events:
                rack_tree = _Tree(rack @ rack_r[i].T + rack_p[i], rack_order)
                _record(findings, t, rack_tree, finishes, [*targets, ("weapon", prop_tree)])
                rack_frames += 1
            checked += 1
    fingers_move = min(min(d) for d in tip_motion.values()) > 1.e-6
    step_clear = not step_heights or min(step_heights) >= -1.e-6
    clear = all(d["max_overlapping_pairs"] == 0 for d in digit_contact.values())
    return dict(passed=not findings and floor_bound <= 1.e-6 and fingers_move and step_clear and clear,
                baked_digit_contact=digit_contact,
                step_frames=len(step_heights),
                min_step_height_m=min(step_heights) if step_heights else None,
                frames=checked, fps=fps, asset_sha256=digest,
                fingertip_displacement_m=tip_motion, floor_lift_required_m=floor_bound,
                intervals_s=[[0., float(start)], [float(end), float(finish)]],
                triangles_by_part={str(k): int(np.sum(names == k)) for k in np.unique(names)},
                body_triangles=len(body_tri), hand_triangles=len(tri), rack_frames=rack_frames,
                finger_joints=len(finger_joints),
                separation_tolerance_m=1.e-6,
                hand_hit_frames=len({f["time_s"] for f in findings if f["surface"] == "hand"}),
                body_hit_frames=len({f["time_s"] for f in findings if f["surface"] == "body"}),
                findings=findings, visual_approval=False)
