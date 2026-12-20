"""Transfer a calculated winged-quadruped performance to an independently bound GLB."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..articulation.contracts import ArticulationSpec, Joint
from ..articulation.ik import two_bone_ik
from ..articulation.motion import (
    MotionClip,
    axis_angle_to_quat,
    clip_world,
    matrix_to_quat,
    quat_multiply,
    quat_to_matrix,
    rest_world,
    swing_twist,
)
from ..articulation.retarget import retarget
from .flight_motion import _foot, _sample, pose, validate
from .flight_rig import parents, rest
from .program import Program
from .projects import digest
from .timing import _pack_glb, _unpack_glb

# The articulation kernel uses Z up and -Y forward.
TO_SOLVER = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


@dataclass
class SolePatch:
    points: np.ndarray
    joints: np.ndarray
    weights: np.ndarray

    @property
    def center(self):
        return self.points.mean(axis=0)

    def evaluate(self, skin: np.ndarray):
        points = np.column_stack((self.points, np.ones(len(self.points))))
        animated = np.einsum("tnkij,nk,nj->tni", skin[:, self.joints], self.weights, points)
        return animated[:, :, :3].mean(axis=1)


def _source_spec() -> ArticulationSpec:
    positions, tree = rest(), parents()
    return ArticulationSpec(
        source_sha256="0" * 64, family="dragon", coordinate_system="right-handed z-up metres, front -y",
        joints=[
            Joint(joint_id=name, parent_id=tree[name], kind="ball",
                  translation=tuple(TO_SOLVER @ (np.array(pos) - (positions[tree[name]] if tree[name] else np.zeros(3)))),
                  rotation_xyzw=(0., 0., 0., 1.), confidence=1.)
            for name, pos in positions.items()
        ],
    )


def _chain(spec: ArticulationSpec, group: str):
    """Return a unique linear chain followed by its immediate branches."""
    members = {j.joint_id for j in spec.joints if j.group == group}
    roots = [j for j in members if spec.joint(j).parent_id not in members]
    if len(roots) != 1:
        raise ValueError(f"missing or ambiguous {group} chain")
    ordered = roots
    while True:
        children = sorted(j for j in members if spec.joint(j).parent_id == ordered[-1])
        if len(children) != 1:
            return ordered, children
        ordered.append(children[0])


def role_map(spec: ArticulationSpec, *, require_wings: bool = True):
    """Use anatomical groups and hierarchy, including rigs with extra shoulder joints."""
    root = next(j.joint_id for j in spec.joints if j.parent_id is None)
    pelvis = [j.joint_id for j in spec.joints if j.semantic == "pelvis"]
    mapping = {(pelvis[0] if len(pelvis) == 1 else root): "body"}
    feet = {}
    for side in ("l", "r"):
        for group, source in (("front_leg", ("front", "elbow", "wrist")),
                              ("back_leg", ("rear", "knee", "ankle"))):
            chain, branches = _chain(spec, f"{group}_{side}")
            if len(chain) < 3 or branches:
                raise ValueError(f"{group}_{side} needs an unambiguous two-link leg and foot")
            foot_roles = [i for i, name in enumerate(chain) if spec.joint(name).semantic == f"{group.removesuffix('_leg')}_foot_{side}"]
            if len(foot_roles) > 1 or (foot_roles and foot_roles[0] < 2):
                raise ValueError(f"ambiguous {group}_{side} effector")
            end = foot_roles[0] + 1 if foot_roles else len(chain)
            # Some anatomies have an explicit upper/lower/ankle chain followed
            # by a foot, toe and unweighted tip. The ankle is the two-link
            # effector; the weighted descendants supply its actual sole patch.
            for i in range(2, end):
                if [spec.joint(j).semantic for j in chain[i-2:i+1]] == [
                    f"{group}_upper_{side}", f"{group}_lower_{side}", f"{group}_ankle_{side}"
                ]:
                    end = i + 1
                    break
            selected = chain[end - 3:end]
            for joint, name in zip(selected, source):
                mapping[joint] = f"{name}_{side}"
            feet[selected[-1]] = (group == "front_leg", side == "l")
        if not require_wings:
            # Grounded movement leaves wing joints in their imported rest configuration.
            continue
        chain, branches = _chain(spec, f"wing_{side}")
        if len(chain) < 3:
            raise ValueError(f"wing_{side} needs shoulder, elbow and wrist")
        source = ["wing", "wing_arm", "wing_hand", "wing_tip"]
        # With branched distal digits, the final joint on the stem is a wrist.
        stem = source[:3] if branches else source
        for joint, i in zip(chain, np.rint(np.linspace(0, len(stem) - 1, len(chain))).astype(int)):
            mapping[joint] = f"{stem[i]}_{side}"
        for joint in branches:
            mapping[joint] = f"wing_tip_{side}"
    for group, names in (("neck", ["neck0", "neck1", "neck2"]), ("tail", [f"tail{i}" for i in range(9)])):
        if any(j.group == group for j in spec.joints):
            chain, branches = _chain(spec, group)
            if branches:
                raise ValueError(f"ambiguous {group} chain")
            for joint, i in zip(chain, np.rint(np.linspace(0, len(names) - 1, len(chain))).astype(int)):
                mapping[joint] = names[i]
    heads = [j.joint_id for j in spec.joints if j.semantic == "head"]
    if len(heads) == 1:
        mapping[heads[0]] = "head"
    return mapping, feet


def _project_limits(clip, spec):
    rotations = clip.rotations.copy()
    for i, joint in enumerate(spec.joints):
        if joint.kind == "fixed":
            rotations[:, i] = [0., 0., 0., 1.]
        elif joint.axis is not None and (joint.kind == "revolute" or joint.swing_limit is not None):
            axis = np.asarray(joint.axis)
            q = rotations[:, i]
            _, angle = swing_twist(q, axis)
            twist = axis_angle_to_quat(np.broadcast_to(axis, (len(q), 3)), angle)
            if joint.kind == "revolute":
                rotations[:, i] = axis_angle_to_quat(np.broadcast_to(axis, (len(q), 3)),
                                                     np.clip(angle, joint.lower, joint.upper))
            else:
                swing = quat_multiply(q, twist * [-1, -1, -1, 1])
                swing *= np.where(swing[:, 3:4] < 0, -1, 1)
                magnitude = 2 * np.arccos(np.clip(swing[:, 3], -1, 1))
                direction = swing[:, :3] / np.maximum(np.linalg.norm(swing[:, :3], axis=1, keepdims=True), 1e-12)
                swing = np.column_stack((direction * np.sin(np.minimum(magnitude, joint.swing_limit)[:, None] / 2),
                                         np.cos(np.minimum(magnitude, joint.swing_limit) / 2)))
                if joint.twist_lower is not None:
                    angle = np.clip(angle, joint.twist_lower, joint.twist_upper)
                rotations[:, i] = quat_multiply(swing, axis_angle_to_quat(np.broadcast_to(axis, (len(q), 3)), angle))
    return MotionClip(clip.fps, clip.joint_ids, rotations, clip.root_translation, name=clip.name, source=clip.source)


def solve(program: Program, target: ArticulationSpec, patches: dict[str, SolePatch] | None = None):
    if target.coordinate_system != "right-handed z-up metres, front -y":
        raise ValueError("transfer needs a normalized Z-up articulation spec")
    if any(not np.allclose(j.rotation_xyzw, (0., 0., 0., 1.), atol=1e-6) for j in target.joints):
        raise ValueError("transfer requires aligned bind orientations")
    phases, duration = program.motion_phases()
    if any(p.intent.target != next(p.id for p in program.parts if p.parent is None) for p in phases):
        raise ValueError("flight actions must target the root body")
    actions = [(p.intent.action, p.intent.seconds, p.intent.rate) for p in phases]
    validate(actions)
    mapping, feet = role_map(target, require_wings=any(action == "fly" for action, _, _ in actions))
    # A free lower leg has no unique bend plane. Infer a hinge for this particular
    # motion from its rest triangle, using the sagittal plane for a straight leg.
    target = target.model_copy(deep=True)
    bind = rest_world(target)
    index = {j.joint_id: i for i, j in enumerate(target.joints)}
    inferred = {}
    for foot in feet:
        middle = target.joint(target.joint(foot).parent_id)
        if middle.kind == "ball":
            upper = target.joint(middle.parent_id)
            a, b, c = bind[[index[upper.joint_id], index[middle.joint_id], index[foot]], :3, 3]
            axis = np.cross(b - a, c - b)
            bend = math.atan2(float(np.linalg.norm(axis)), float((b - a) @ (c - b)))
            if np.linalg.norm(axis) < 1e-9:
                axis = np.array([1., 0., 0.])
            axis /= np.linalg.norm(axis)
            limit = middle.swing_limit or math.pi
            # The measured bend axis defines the anatomical side of the joint.
            # Reaching a straight leg is valid; crossing it to the reflected
            # solution creates a knee flip between otherwise planted poses.
            lower = max(-limit, -bend)
            upper_limit = min(limit, math.pi - bend)
            target.joints[index[middle.joint_id]] = middle.model_copy(update={
                "kind": "revolute", "axis": tuple(axis), "lower": lower, "upper": upper_limit,
                "swing_limit": None, "twist_lower": None, "twist_upper": None,
            })
            inferred[middle.joint_id] = axis.tolist()
    source = _source_spec()
    names = [j.joint_id for j in source.joints]
    count = math.ceil(duration * 60 - 1e-8) + 1
    times = np.linspace(0, duration, count)
    world = np.array([[frame[name] for name in names] for frame in (pose(t, actions) for t in times)])
    # The imported wings start from their own bind shape. Apply motion relative to the
    # source's folded pose so the target is not folded twice.
    rotations = world[:, :, :3, :3].copy()
    rotations = rotations @ rotations[0].transpose(0, 2, 1)
    rotations = TO_SOLVER @ rotations @ TO_SOLVER.T
    local = rotations.copy()
    for i, joint in enumerate(source.joints):
        if joint.parent_id:
            local[:, i] = rotations[:, names.index(joint.parent_id)].transpose(0, 2, 1) @ rotations[:, i]
    travel = (world[:, 0, :3, 3] - world[0, 0, :3, 3]) @ TO_SOLVER.T
    clip = MotionClip((count - 1) / duration, names, matrix_to_quat(local), travel,
                      name=program.asset, source="calculated flight")
    clip, report = retarget(clip, source, target, mapping=mapping, relative=True, scale_root=False)
    index = {j.joint_id: i for i, j in enumerate(target.joints)}
    bind = rest_world(target)
    for name, (_, left) in feet.items():
        side = bind[index[name], 0, 3]
        if (side > 0) != left or abs(side) < 1e-6:
            raise ValueError(f"foot role has the wrong geometric side: {name}")
    source_bind = rest_world(source)
    scales = []
    for joint in feet:
        ids = [joint, target.joint(joint).parent_id]
        ids.append(target.joint(ids[-1]).parent_id)
        original = [mapping[j] for j in ids]
        length = lambda points: np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        scales.append(length(bind[[index[j] for j in ids], :3, 3]) /
                      length(source_bind[[names.index(j) for j in original], :3, 3]))
    scale = float(np.median(scales))
    clip.root_translation *= scale
    states = [_sample(t, actions) for t in times]
    # Allow a crouch on straighter imported legs while preserving the endpoint rest pose.
    clip.root_translation[:, 2] -= scale * np.array([0.14 * state.walk for state in states])
    clip = _project_limits(clip, target)
    requested = {}
    ground = min(float(p.center[2]) for p in patches.values()) if patches else 0.
    desired_pads = {}
    for joint, (front, left) in feet.items():
        displacement = np.array([_foot(state, front, left)[:2] for state in states])
        points = np.tile(bind[index[joint], :3, 3], (count, 1))
        points[:, 1] -= scale * displacement[:, 1]
        offset = ground - patches[joint].center[2] if patches else 0.
        points[:, 2] += scale * displacement[:, 0] + offset
        requested[joint] = points
        if patches:
            desired_pads[joint] = points + patches[joint].center - bind[index[joint], :3, 3]
    # An imported rig can have nearly straight legs or feet at different bind heights.
    # Lower the body only as needed to make the requested foot locations reachable.
    def reach_drop(clip, targets):
        positions = clip_world(target, clip)[:, :, :3, 3]
        adjustment = np.zeros(count)
        for joint, points in targets.items():
            knee = target.joint(joint).parent_id
            hip = target.joint(knee).parent_id
            chain = bind[[index[j] for j in (hip, knee, joint)], :3, 3]
            reach = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum() * 0.985
            delta = positions[:, index[hip]] - points
            allowed_height = np.sqrt(np.maximum(0, reach**2 - np.sum(delta[:, :2]**2, axis=1)))
            adjustment = np.maximum(adjustment, delta[:, 2] - allowed_height)
        return adjustment

    drop = reach_drop(clip, requested)
    clip.root_translation[:, 2] -= drop
    for joint, points in requested.items():
        clip = two_bone_ik(clip, target, joint, points, np.ones(count))
    clip = _project_limits(clip, target)
    pad_error = {}
    if patches:
        inverse = np.linalg.inv(bind)
        # Correct the position of the actual skinned sole, which is offset from the joint.
        # Repeat because bending changes orientation and therefore the patch offset.
        for _ in range(5):
            skin = clip_world(target, clip) @ inverse
            corrected = {}
            for joint, patch in patches.items():
                current = patch.evaluate(skin)
                adjustment = desired_pads[joint] - current
                positions = clip_world(target, clip)[:, index[joint], :3, 3]
                corrected[joint] = positions + adjustment
            extra_drop = reach_drop(clip, corrected)
            clip.root_translation[:, 2] -= extra_drop
            drop += extra_drop
            for joint, points in corrected.items():
                clip = two_bone_ik(clip, target, joint, points, np.ones(count))
            clip = _project_limits(clip, target)
        skin = clip_world(target, clip) @ inverse
        pad_error = {joint: float(np.linalg.norm(patch.evaluate(skin) - desired_pads[joint], axis=1).max())
                     for joint, patch in patches.items()}
    measured = clip_world(target, clip)
    residual = {joint: float(np.linalg.norm(measured[:, index[joint], :3, 3] - points, axis=1).max())
                for joint, points in requested.items()}
    return clip, times, {"role_map": mapping, "rest_scale": scale, "foot_target_error_m": residual,
                         "ground_from_bind_m": ground if patches else None,
                         "sole_target_error_m": pad_error,
                         "max_reach_adjustment_m": float(drop.max()),
                         "inferred_bend_axes": inferred,
                         "retarget": report}


def _read_view(doc, blob, accessor_id, width, component=5126):
    acc = doc["accessors"][accessor_id]
    view = doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype({5126: "<f4", 5123: "<u2", 5121: "u1"}[component])
    if acc["componentType"] != component or view.get("byteStride", width * dtype.itemsize) != width * dtype.itemsize or "sparse" in acc:
        raise ValueError("expected a dense skin accessor")
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    if (view.get("buffer", 0) != 0 or start < 0
            or acc.get("byteOffset", 0) + acc["count"] * width * dtype.itemsize > view["byteLength"]):
        raise ValueError("skin accessor is outside its buffer view")
    return np.frombuffer(blob, dtype=dtype, count=acc["count"] * width, offset=start).reshape(-1, width)


def _sole_sites(doc, blob, rig, *, with_surface=False):
    """Estimate a foot patch from the bottom of the vertices primarily bound to that joint."""
    _, feet = role_map(rig, require_wings=False)
    skin = doc["skins"][0]
    slots = {doc["nodes"][node]["name"]: i for i, node in enumerate(skin["joints"])}
    rig_index = {j.joint_id: i for i, j in enumerate(rig.joints)}
    remap = np.array([rig_index[doc["nodes"][node]["name"]] for node in skin["joints"]])
    surfaces = [n for n in doc["nodes"] if n.get("skin") == 0 and "mesh" in n]
    if not surfaces:
        raise ValueError("skin has no surface")
    candidates = {name: [] for name in feet}
    surface_patches = []
    children = rig.children()

    def subtree(name):
        return [name, *(child for direct in children[name] for child in subtree(direct))]

    foot_slots = {name: [slots[child] for child in subtree(name)] for name in feet}
    for node in surfaces:
        if "matrix" in node or any(k in node for k in ("translation", "rotation", "scale")):
            raise ValueError("normalize mesh nodes before estimating sole contact")
        for p in doc["meshes"][node["mesh"]]["primitives"]:
            attrs = p["attributes"]
            if "JOINTS_1" in attrs or "WEIGHTS_1" in attrs:
                raise ValueError("transfer contact estimator supports up to four skin influences")
            xyz = _read_view(doc, blob, attrs["POSITION"], 3) @ TO_SOLVER.T
            joints = _read_view(doc, blob, attrs["JOINTS_0"], 4, doc["accessors"][attrs["JOINTS_0"]]["componentType"])
            weights = _read_view(doc, blob, attrs["WEIGHTS_0"], 4)
            if (not np.isfinite(weights).all() or np.any(weights < 0) or np.any(joints >= len(remap))
                    or not np.allclose(weights.sum(axis=1), 1., atol=1e-4)):
                raise ValueError("invalid skin weights")
            if with_surface:
                surface_patches.append(SolePatch(xyz, remap[joints], weights))
            for name in feet:
                strength = (weights * np.isin(joints, foot_slots[name])).sum(axis=1)
                mask = strength > 0.3
                candidates[name].append((xyz[mask], remap[joints[mask]], weights[mask]))
    sites = {}
    for name, arrays in candidates.items():
        points, joints, weights = [np.concatenate(column) for column in zip(*arrays)]
        if len(points) < 3 or not np.isfinite(points).all():
            raise ValueError(f"unmeasured sole surface on {name}")
        height = np.quantile(points[:, 2], 0.15)
        mask = points[:, 2] <= height
        sites[name] = SolePatch(points[mask], joints[mask], weights[mask])
    return (sites, surface_patches) if with_surface else sites


def _airborne_clearance(program, rig, clip, times, surfaces, ground, scale):
    """Check the complete skinned surface and raise airborne poses as a unit."""
    phases = [(p.action, p.seconds, p.rate) for p in program.phases]
    states = [_sample(float(t), phases) for t in times]
    airborne = np.array([min(_foot(s, f, l)[0] for f in (True, False) for l in (True, False)) * scale > .025
                         and not s.cycles for s in states])
    if not airborne.any():
        return 0.0
    skin = clip_world(rig, clip) @ np.linalg.inv(rest_world(rig))
    minimum = np.full(len(times), np.inf)
    for surface in surfaces:
        coordinates = np.column_stack((surface.points, np.ones(len(surface.points))))
        # Avoid allocating a frame-by-vertex matrix for a detailed reconstructed body.
        for start in range(0, len(times), 8):
            section = slice(start, start + 8)
            transformed = np.einsum("tnkj,nk,nj->tn", skin[section][:, surface.joints, 2, :],
                                    surface.weights, coordinates)
            minimum[section] = np.minimum(minimum[section], transformed.min(axis=1))
    needed = np.where(airborne, np.maximum(0.0, ground + .01 - minimum), 0.0)
    # Extend the lift smoothly to adjacent already-airborne frames. A correction
    # is forbidden during intended ground contacts.
    lift = needed.copy()
    for offset in range(1, min(16, len(times))):
        weight = .5 * (1 + math.cos(math.pi * offset / 16))
        lift[offset:] = np.maximum(lift[offset:], needed[:-offset] * weight)
        lift[:-offset] = np.maximum(lift[:-offset], needed[offset:] * weight)
    lift *= airborne
    clip.root_translation[:, 2] += lift
    return float(lift.max())


def _binding(doc, blob, spec):
    """Check the GLB's named bones and inverse binds against the aligned solver rig."""
    if len(doc.get("skins", [])) != 1:
        raise ValueError("transfer needs one verified skin")
    skin = doc["skins"][0]
    nodes = doc["nodes"]
    joint_nodes = {nodes[i]["name"]: i for i in skin["joints"]}
    if set(joint_nodes) != {j.joint_id for j in spec.joints} or len(joint_nodes) != len(skin["joints"]):
        raise ValueError("skin does not match the rig joint IDs")
    parent = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    for joint in spec.joints:
        i = joint_nodes[joint.joint_id]
        node = nodes[i]
        if ("matrix" in node or not np.allclose(node.get("rotation", [0, 0, 0, 1]), [0, 0, 0, 1])
                or not np.allclose(node.get("scale", [1, 1, 1]), [1, 1, 1])
                or not np.allclose(node.get("translation", [0, 0, 0]), joint.translation, atol=1e-6)):
            raise ValueError(f"rest transform differs for {joint.joint_id}")
        if joint.parent_id:
            if parent.get(i) != joint_nodes[joint.parent_id]:
                raise ValueError(f"parent differs for {joint.joint_id}")
        else:
            outer = nodes[parent[i]] if i in parent else {}
            if (parent.get(parent.get(i)) is not None or "matrix" in outer
                    or not np.allclose(quat_to_matrix(np.array(outer.get("rotation", [0., 0., 0., 1.]))), TO_SOLVER.T, atol=1e-6)
                    or not np.allclose(outer.get("translation", [0, 0, 0]), 0)
                    or not np.allclose(outer.get("scale", [1, 1, 1]), 1)):
                raise ValueError("expected a single Z-up to glTF basis transform")
    matrices = _read_view(doc, blob, skin["inverseBindMatrices"], 16).reshape(-1, 4, 4).transpose(0, 2, 1)
    conversion = np.eye(4)
    conversion[:3, :3] = TO_SOLVER.T
    world = conversion @ rest_world(spec)
    expected = {j.joint_id: np.linalg.inv(world[i]) for i, j in enumerate(spec.joints)}
    if not np.allclose(matrices, [expected[nodes[i]["name"]] for i in skin["joints"]], atol=1e-5):
        raise ValueError("inverse bind matrices differ from the target rig")
    return joint_nodes


def _append_animation(program, doc, original, rig, joints, clip, times, imported=None):
    if any(a.get("name") == program.asset for a in doc.get("animations", [])):
        raise ValueError("choose a distinct performance name")
    blob = bytearray(original)

    def store(values, kind):
        values = np.asarray(values, dtype="<f4")
        view = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": values.nbytes})
        blob.extend(values.tobytes())
        entry = {"bufferView": view, "componentType": 5126, "count": len(values), "type": kind}
        if kind == "SCALAR":
            entry.update(min=[float(values.min())], max=[float(values.max())])
        doc["accessors"].append(entry)
        return len(doc["accessors"]) - 1

    clock = store(times, "SCALAR")
    anim = {"name": program.asset, "channels": [], "samplers": [],
            "extras": {"program_revision": program.revision,
                       "motion_phases": [p.model_dump(mode="json") for p in program.motion_phases()[0]]}}

    def channel(name, path, accessor):
        anim["channels"].append({"sampler": len(anim["samplers"]), "target": {"node": joints[name], "path": path}})
        anim["samplers"].append({"input": clock, "output": accessor, "interpolation": "LINEAR"})

    if imported is not None:
        tracks = imported.tracks(clip)
    else:
        tracks = ((j.joint_id, clip.rotations[:, i], clip.root_translation + j.translation if j.parent_id is None else None)
                  for i, j in enumerate(rig.joints))
    for name, rotation, translation in tracks:
        q = rotation.copy()
        signs = np.where((q[1:] * q[:-1]).sum(axis=1) < 0, -1., 1.)
        q[1:] *= np.cumprod(signs)[:, None]
        channel(name, "rotation", store(q, "VEC4"))
        if translation is not None:
            channel(name, "translation", store(translation, "VEC3"))
    doc.setdefault("animations", []).append(anim)
    doc["buffers"][0]["byteLength"] = len(blob)
    return _pack_glb(doc, blob)


def append_motion(program: Program, source: bytes, rig: ArticulationSpec, clip: MotionClip):
    """Attach a solved or sampled motion to a verified aligned skin, keeping its prior clips."""
    if program.reference_sha256 and program.reference_sha256 != digest(source):
        raise ValueError("program references a different surface")
    if clip.joint_ids != [j.joint_id for j in rig.joints] or clip.translations is not None:
        raise ValueError("motion requires matching joint order and rotation-only local tracks")
    phases, duration = program.motion_phases()
    if clip.frames != round(duration * clip.fps) + 1:
        raise ValueError("motion clock differs from authored duration")
    times = []
    last = 0
    for phase in phases:
        end = round(phase.end_fraction * duration * clip.fps)
        if end <= last:
            raise ValueError("phase is shorter than one sample")
        times.extend(np.linspace(phase.start_fraction * duration, phase.end_fraction * duration, end - last + 1)[:-1])
        last = end
    times.append(duration)
    times = np.asarray(times)
    doc, original = _unpack_glb(source)
    joints = _binding(doc, original, rig)
    result = _append_animation(program, doc, original, rig, joints, clip, times)
    return result, {"revision": program.revision, "source_sha256": digest(source), "sha256": digest(result),
                    "duration_seconds": duration, "samples": clip.frames, "status": "unreviewed authored motion",
                    "max_clock_adjustment_s": float(np.max(abs(times - np.arange(clip.frames) / clip.fps)))}


def preview(program: Program, source: bytes, rig: ArticulationSpec | None = None):
    if program.reference_sha256 and program.reference_sha256 != digest(source):
        raise ValueError("program references a different surface")
    doc, original = _unpack_glb(source)
    imported = None
    if rig is None:
        from .rig_import import read_rig

        imported = read_rig(doc, original, digest(source), _read_view)
        rig, joints = imported.spec, imported.nodes
    else:
        joints = _binding(doc, original, rig)
    sites, surfaces = _sole_sites(doc, original, rig, with_surface=True)
    clip, times, report = solve(program, rig, sites)
    if imported:
        report["airborne_clearance_lift_m"] = _airborne_clearance(
            program, rig, clip, times, surfaces, report["ground_from_bind_m"], report["rest_scale"])
    result = _append_animation(program, doc, original, rig, joints, clip, times, imported)
    return result, {**report, "status": "unreviewed_transfer", "source_sha256": digest(source),
                    "sha256": digest(result), "revision": program.revision, "duration_seconds": float(times[-1]),
                    "samples": len(times), "sole_sites": {name: patch.center.tolist() for name, patch in sites.items()},
                    "inferred_rig": rig.model_dump(mode="json") if imported else None,
                    "bind_error": imported.bind_error if imported else None}
