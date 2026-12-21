"""Ground a raised entry boot while a held prop rests on its rack."""

from __future__ import annotations

import math

import numpy as np

from ..articulation.ik import _hinge_angle, _hinge_for_reach, _rotation_matrix
from ..articulation.motion import matrix_to_quat, quat_to_matrix
from ..articulation.retarget import _rotation_between
from .texture_regions import _array
from .timing import _pack_glb, _read


def _unit(v):
    n = np.linalg.norm(v)
    if n < 1.e-7:
        raise ValueError("ambiguous knee plane or pelvis axis")
    return v/n


def _chain(nodes, target, joint=None):
    """Keep the ankle's sole orientation fixed and preserve both bone lengths."""
    (hip, knee, ankle), (thigh, shin, boot) = nodes
    a = np.linalg.norm(knee-hip)
    b = np.linalg.norm(ankle-knee)
    direction = _unit(target-hip)
    reach = np.linalg.norm(target-hip)
    if not abs(a-b) < reach < a+b:
        raise ValueError("entry step beyond leg reach")
    if joint is not None and joint.kind == "revolute":
        # Solve distance about the measured hinge, then swing the entire
        # chain onto the target. Independent world-space aims introduce
        # sideways knee rotation whenever the bind offsets are not coplanar.
        axis = np.asarray(joint.axis)
        frame = thigh @ quat_to_matrix(joint.rotation_xyzw)
        lower = shin.T @ (ankle-knee)
        current = _hinge_angle(matrix_to_quat(frame.T @ shin), axis)

        def distance(angle):
            return np.linalg.norm(knee-hip + frame @ _rotation_matrix(axis, angle) @ lower)

        angle = _hinge_for_reach(frame, axis, lower, knee-hip, reach,
                                 joint.lower, joint.upper, current, distance)
        second = frame @ _rotation_matrix(axis, angle)
        bend = knee-hip + second @ lower
        aim = _rotation_between(bend, target-hip)
        if np.linalg.norm(hip + aim @ bend - target) > 1.e-6:
            raise ValueError("entry step beyond hinge limits")
        return (hip, hip + aim @ (knee-hip), target), (aim @ thigh, aim @ second, boot)
    # Reproject the measured bend direction into each new knee plane.
    old = _unit(ankle-hip)
    pole = knee-hip - old*np.dot(old, knee-hip)
    pole = _unit(pole-direction*np.dot(pole, direction))
    x = (reach**2 + a**2 - b**2)/(2*reach)
    next_knee = hip + x*direction + np.sqrt(max(0., a*a-x*x))*pole
    first = _rotation_between(knee-hip, next_knee-hip) @ thigh
    second = _rotation_between(ankle-knee, target-next_knee) @ shin
    return (hip, next_knee, target), (first, second, boot)


def _pose(clip, parent):
    from .handling import _world
    from .handling_audit import _matrices

    doc, blob = clip.doc, clip.blob
    skin = doc["skins"][0]
    labels = {doc["nodes"][index]["name"]: index for index in skin["joints"]}
    m = doc["meshes"][doc["nodes"][parent]["mesh"]]
    prim = m["primitives"][0]
    attrs = prim["attributes"]
    joints = _array(doc, blob, attrs["JOINTS_0"], 4)
    weights = _array(doc, blob, attrs["WEIGHTS_0"], 4)
    t = np.array([0.])
    xyz = _array(doc, blob, attrs["POSITION"], 3).astype(float)
    if prim.get("targets"):
        w = clip.sample(parent, "weights", t, tuple(m.get('weights', [0.]*len(prim['targets']))))[0]
        for k in np.flatnonzero(w):
            xyz += w[k]*_array(doc, blob, prim["targets"][k]["POSITION"], 3)
    transforms = _matrices(clip, parent, t)[0]
    placed = np.zeros_like(xyz)
    for joint in np.unique(joints):
        w = np.sum(weights*(joints == joint), axis=1)
        used = np.flatnonzero(w > 0)
        placed[used] += (xyz[used] @ transforms[joint, :, :3].T + transforms[joint, :, 3])*w[used, None]
    inverse = _array(doc, blob, skin["inverseBindMatrices"], 16).reshape(-1, 4, 4).transpose(0, 2, 1)
    legs = []
    for side in ("l", "r"):
        indices = [labels[name+"_"+side] for name in ("thigh", "calf", "foot")]
        slots = [skin["joints"].index(i) for i in indices]
        poses = [_world(clip, i, t) for i in indices]
        points, rotations = (np.stack([pose[k][0] for pose in poses]) for k in (0, 1))
        strong = (weights*(joints == slots[-1])).sum(axis=1) > .5
        if not strong.any():
            raise ValueError("missing measured boot")
        low = float(placed[strong, 1].min())
        coeff, local = [], []
        remainder = placed[strong].copy()
        for slot in slots:
            w = (weights[strong]*(joints[strong] == slot)).sum(axis=1)
            coeff.append(w)
            local.append(xyz[strong] @ inverse[slot, :3, :3].T + inverse[slot, :3, 3])
            orig = xyz[strong] @ transforms[slot, :, :3].T + transforms[slot, :, 3]
            remainder -= orig*w[:, None]
        legs.append(dict(side=side, points=points, rotations=rotations, nodes=indices,
                         low=low, local=local, weights=coeff, remainder=remainder))
    return sorted(legs, key=lambda leg: leg["low"])


def _clearance(leg, solved):
    """Lowest actual skinned vertex, including mixed ankle and shin weights."""
    xyz = leg["remainder"][:, 1].copy()
    for local, w, p, r in zip(leg["local"], leg["weights"], *solved):
        xyz += w*(local @ r[1] + p[1])
    return float(xyz.min())


def _stance(support, active, joint=None):
    # Mirror the support ankle through the pelvis, then solve height using
    # the actual boot surface. Lowering a raised toe in place can require
    # stretching both leg bones beyond their measured lengths.
    hip, _, ankle = active["points"]
    other, _, plant = support["points"]
    lateral = _unit((hip-other)*[1., 0., 1.])
    target = plant - 2.*lateral*np.dot(lateral, plant-.5*(hip+other))
    target[1] = ankle[1] - active["low"] + support["low"]
    chain = active["points"], active["rotations"]
    reach = np.linalg.norm(np.diff(active["points"], axis=0), axis=1).sum()
    for _ in range(8):
        d = target-hip
        flat = d*[1., 0., 1.]
        # Reserve a small amount of flexion at the straight-leg singularity.
        allowed = math.sqrt(max(0., (.995*reach)**2 - d[1]**2))
        if np.linalg.norm(flat) > allowed:
            target = target - flat + allowed*_unit(flat)
        low = _clearance(active, _chain(chain, target, joint))
        error = support["low"]-low
        if abs(error) < 1.e-7:
            return target
        target[1] += error
    raise ValueError("boot did not settle into a reachable stance")


def _store(doc, blob, data, kind):
    data = np.ascontiguousarray(data, dtype="<f4")
    doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=data.nbytes))
    blob.extend(data.tobytes())
    accessor = dict(bufferView=len(doc["bufferViews"])-1, count=len(data), componentType=5126, type=kind)
    if kind == "SCALAR":
        accessor.update(min=[float(data.min())], max=[float(data.max())])
    doc["accessors"].append(accessor)
    return len(doc["accessors"])-1


def prepend_stance(source: bytes, asset: str, events, *, rig=None):
    """Ground a raised boot until retraction, then step into untouched source keys."""
    from .handling import _continuous, _world

    clip = _read(source, asset)
    doc, binary = clip.doc, bytearray(clip.blob)
    nodes = doc["nodes"]
    parent, = [i for i, n in enumerate(nodes) if n.get("skin") == 0 and n.get("name") != "articulated_hand"]
    transition = next(e for e in events if e["phase"] == "retract")
    start, end = transition["start"], transition["end"]
    support, active = _pose(clip, parent)
    report = dict(side=active["side"], original_clearance_m=active["low"],
                  planted_clearance_m=support["low"], corrected=False)
    if support["low"] < -1.e-5 or support["low"] > .005:
        raise ValueError("entry requires one supporting boot on the ground")
    if active["low"] - support["low"] < .002:
        return source, report
    joint = rig.joint(nodes[active["nodes"][1]]["name"]) if rig is not None else None
    target = _stance(support, active, joint)
    originals = active["points"], active["rotations"]
    ankle = originals[0][-1]
    length = end-start
    samples = np.linspace(0., 1., math.ceil(length*120)+1)
    times = (start+length*samples[:-1]).astype("<f4")
    # Match the incoming ankle's velocity while keeping takeoff stationary.
    foot = active["nodes"][-1]
    track_id = clip.tracks[foot, "rotation"][0]
    first = clip.times[track_id][:2]
    p, _ = _world(clip, foot, first)
    velocity = (p[1]-p[0])/(first[1]-first[0])
    if np.linalg.norm(velocity)*length > 2*np.linalg.norm(ankle-target):
        raise ValueError("entry step incompatible with initial ankle velocity")
    phases = samples**3*(10. - 15.*samples + 6.*samples**2)
    trajectory = target + (ankle-target)*phases[:, None]
    trajectory[:, 1] += 2*(ankle[1]-target[1])*phases*(1.-phases)
    trajectory += velocity*length*((samples-1.)*samples**3)[:, None]
    solved = [_chain(originals, goal, joint) for goal in trajectory]
    clearance = np.asarray([_clearance(active, pose) for pose in solved])
    if clearance.min() < -1.e-6:
        raise ValueError("entry step crosses the floor")
    world = np.stack([r for _, r in solved])
    thigh = active["nodes"][0]
    hip_parent, = [i for i, n in enumerate(nodes) if thigh in n.get("children", [])]
    pelvis = _world(clip, hip_parent, np.array([0.]))[1][0]
    animation = doc["animations"][clip.index]
    for i, node in enumerate(active["nodes"]):
        key, values, mode = clip.tracks[node, "rotation"]
        original = clip.times[key]
        if abs(original[0]-end) > 1.e-6 or mode != "LINEAR" or times[-1] >= original[0]:
            raise ValueError("expected retimed linear leg motion")
        base = pelvis.T if not i else world[:, i-1].transpose(0, 2, 1)
        q = matrix_to_quat(base @ world[:, i])
        if abs(q[-1] @ values[0]) < 1. - 1.e-6:
            raise ValueError("entry does not join walking pose")
        q = _continuous(q[::-1])[::-1]
        q *= np.sign(q[-1] @ values[0])
        channel, = [c for c in animation["channels"] if c["target"]["node"] == node
                    and c["target"]["path"] == "rotation"]
        animation["samplers"][channel["sampler"]] = dict(
            input=_store(doc, binary, np.r_[times, original], "SCALAR"),
            output=_store(doc, binary, np.vstack([q[:-1], values]), "VEC4"), interpolation="LINEAR")
    doc["buffers"][0]["byteLength"] = len(binary)
    report.update(corrected=True, added_keys=len(times), corrected_clearance_m=float(clearance[0]),
                  min_step_clearance_m=float(clearance.min()), travel_m=float(np.linalg.norm(target-ankle)),
                  side=active["side"], stationary_until_s=float(start))
    return _pack_glb(doc, binary), report
