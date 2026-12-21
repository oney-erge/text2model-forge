"""Transfer a calculated winged-quadruped performance to an independently bound GLB."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..articulation.contracts import ArticulationSpec, Joint
from ..articulation.dof import audit_dof, project_rotations
from ..articulation.ik import two_bone_ik
from ..articulation.motion import (
    MotionClip,
    axis_angle_to_quat,
    clip_world,
    matrix_to_quat,
    quat_multiply,
    quat_to_matrix,
    rest_world,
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


def _assist_walk(clip, rig, bind, index, feet, patches, requested):
    """Share reach with free shoulders and hocks before solving knees.

    Only use explicit leg roles. Preserve both the paw's world orientation
    and its requested contact. A hock weighted into the sole must stay fixed.
    """
    world = clip_world(rig, clip)
    children = rig.children()
    assists = {}
    for name, (front, left) in feet.items():
        ankle = rig.joint(name)
        lower = rig.joint(ankle.parent_id)
        upper = rig.joint(lower.parent_id)
        side = "l" if left else "r"
        i, knee, hip = index[name], index[lower.joint_id], index[upper.joint_id]
        points = requested[name]
        if front:
            if upper.parent_id is None:
                continue
            anchor = rig.joint(upper.parent_id)
            if (anchor.semantic != f"front_leg_shoulder_{side}" or anchor.kind != "ball"
                    or upper.kind != "ball" or len(children[anchor.joint_id]) != 1):
                continue
            j = index[anchor.joint_id]
            # One damped sagittal rotation toward the bind hip-to-ankle
            # distance. The derivative vanishes for a straight lever.
            p = np.asarray(upper.translation)
            q = np.einsum("tji,tj->ti", world[:, j, :3, :3], points - world[:, j, :3, 3])
            span = np.linalg.norm(bind[hip, :3, 3] - bind[i, :3, 3])
            error = np.sum((q - p) ** 2, axis=1) - span ** 2
            derivative = 2 * (q[:, 2] * p[1] - q[:, 1] * p[2])
            angle = np.divide(error, derivative, out=np.zeros_like(error),
                              where=np.abs(derivative) > 0.05 * span**2)
            angle = np.clip(0.75 * angle, -0.08, 0.08)
            delta = axis_angle_to_quat(np.array([1., 0., 0.]), angle)
            clip.rotations[:, j] = quat_multiply(clip.rotations[:, j], delta)
            clip.rotations[:, hip] = quat_multiply(delta * [-1, -1, -1, 1], clip.rotations[:, hip])
            assists[anchor.joint_id] = float(abs(angle).max())
        elif len(children[name]) == 1:
            foot = rig.joint(children[name][0])
            patch = patches[name]
            if (foot.semantic != f"back_foot_{side}" or ankle.kind != "ball" or foot.kind != "ball"
                    or np.any((patch.joints == i) & (patch.weights > 1e-5))):
                continue
            # Let a free hock follow the leg's pitch. Counter-rotate the
            # paw and move the IK goal by the change of the foot offset.
            k = index[foot.joint_id]
            leg = world[:, hip, :3, 3] - points
            rest_leg = bind[hip, :3, 3] - bind[i, :3, 3]
            pitch = np.arctan2(-leg[:, 1], leg[:, 2]) - np.arctan2(-rest_leg[1], rest_leg[2])
            pitch = np.clip(pitch, -0.55, 0.55)
            old = world[:, i, :3, :3]
            moved = quat_to_matrix(axis_angle_to_quat(np.array([1., 0., 0.]), pitch)) @ old
            clip.rotations[:, i] = matrix_to_quat(world[:, knee, :3, :3].transpose(0, 2, 1) @ moved)
            clip.rotations[:, k] = matrix_to_quat(moved.transpose(0, 2, 1) @ world[:, k, :3, :3])
            points -= (moved - old) @ np.asarray(foot.translation)
            assists[name] = float(abs(pitch).max())
    return assists


def solve(program: Program, target: ArticulationSpec, patches: dict[str, SolePatch] | None = None):
    program.require_unscored()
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
    source_bind = rest_world(source)
    lengths, scales = [], []
    for joint, (_, left) in feet.items():
        side = bind[index[joint], 0, 3]
        if (side > 0) != left or abs(side) < 1e-6:
            raise ValueError(f"foot role has the wrong geometric side: {joint}")
        ids = [joint, target.joint(joint).parent_id]
        ids.append(target.joint(ids[-1]).parent_id)
        chain = bind[[index[j] for j in ids], :3, 3]
        original = source_bind[[names.index(mapping[j]) for j in ids], :3, 3]
        lengths.append(float(np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()))
        scales.append(lengths[-1] / np.linalg.norm(np.diff(original, axis=0), axis=1).sum())
    scale = float(np.median(scales))
    if min(lengths) <= 1e-8:
        raise ValueError("cannot transfer onto a zero-length leg")
    # A long dragon stride can fold the opposite knee to reach one trailing
    # paw. Fit the cadence to the shortest leg, keeping time and travel fixed.
    walk_cycles = None
    walk = None
    step_scale = 1.
    if target.family == "quadruped" and patches and len(actions) == 1 and actions[0][0] == "walk":
        original = _sample(duration, actions)
        distance = original.z * scale
        count_limit = math.ceil(actions[0][1] * 2)
        walk_cycles = max(original.cycles, min(count_limit, math.ceil(distance / (0.5 * min(lengths)))))
        step_scale = original.z / _sample(duration, actions, walk_cycles=walk_cycles).z
        walk = {"cycles": walk_cycles, "forward_m": distance, "stance_frames_inclusive": {}}
    count = math.ceil(duration * 60 - 1e-8) + 1
    times = np.linspace(0, duration, count)
    frames = (pose(t, actions, walk_cycles=walk_cycles) for t in times)
    world = np.array([[frame[name] for name in names] for frame in frames])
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
    clip.root_translation *= scale * step_scale
    states = [_sample(t, actions, walk_cycles=walk_cycles) for t in times]
    if walk is None:
        clip.root_translation[:, 2] -= scale * np.array([0.14 * state.walk for state in states])
    clip = project_rotations(target, clip)
    requested = {}
    ground = min(float(p.center[2]) for p in patches.values()) if patches else 0.
    if walk:
        # A patch center lies above its lowest vertex. Place the bottoms on
        # the world floor, preserving the original bind and all leg offsets.
        center_height = max(float(p.center[2] - p.points[:, 2].min()) for p in patches.values())
        walk["bind_sole_center_m"] = ground
        walk["ground_shift_m"] = center_height - ground
        clip.root_translation[:, 2] += center_height - ground
        ground = center_height
    desired_pads = {}
    for joint, (front, left) in feet.items():
        displacement = np.array([_foot(state, front, left)[:2] for state in states])
        points = np.tile(bind[index[joint], :3, 3], (count, 1))
        points[:, 1] -= scale * step_scale * displacement[:, 1]
        offset = ground - patches[joint].center[2] if patches else 0.
        lift = scale * displacement[:, 0]
        if walk:
            lift *= min(1., 0.045 * min(lengths) / max(float(lift.max()), 1e-9))
            stance = lift <= 1e-9
            runs = np.flatnonzero(np.diff(np.r_[False, stance, False])).reshape(-1, 2)
            walk["stance_frames_inclusive"][joint] = (runs - [0, 1]).tolist()
        points[:, 2] += lift + offset
        requested[joint] = points
        if patches:
            desired_pads[joint] = points + patches[joint].center - bind[index[joint], :3, 3]
    if walk:
        walk["assisted_joints_max_rad"] = _assist_walk(clip, target, bind, index, feet, patches, requested)
        clip = project_rotations(target, clip)
    # An imported rig can have nearly straight legs or feet at different bind heights.
    # Lower the body only as needed to make the requested foot locations reachable.
    def reach_drop(clip, targets):
        positions = clip_world(target, clip)[:, :, :3, 3]
        adjustment = np.zeros(count)
        for joint, points in targets.items():
            knee = target.joint(joint).parent_id
            hip = target.joint(knee).parent_id
            chain = bind[[index[j] for j in (hip, knee, joint)], :3, 3]
            reach = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum() * (0.995 if walk else 0.985)
            delta = positions[:, index[hip]] - points
            allowed_height = np.sqrt(np.maximum(0, reach**2 - np.sum(delta[:, :2]**2, axis=1)))
            adjustment = np.maximum(adjustment, delta[:, 2] - allowed_height)
        return adjustment

    drop = reach_drop(clip, requested)
    clip.root_translation[:, 2] -= drop
    for joint, points in requested.items():
        clip = two_bone_ik(clip, target, joint, points, np.ones(count))
    clip = project_rotations(target, clip)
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
            clip = project_rotations(target, clip)
        skin = clip_world(target, clip) @ inverse
        for joint, patch in patches.items():
            centers = patch.evaluate(skin)
            pad_error[joint] = float(np.linalg.norm(centers - desired_pads[joint], axis=1).max())
            if walk:
                # Measure the weighted pad, not just the ankle or the
                # requested target. Interpolated frames still need playback.
                slip, height = 0., 0.
                for first, last in walk["stance_frames_inclusive"][joint]:
                    points = centers[first:last + 1]
                    slip = max(slip, float(np.linalg.norm(points[:, :2] - points[0, :2], axis=1).max()))
                    height = max(height, float(abs(points[:, 2] - ground).max()))
                walk.setdefault("keyframe_stance", {})[joint] = {
                    "max_slip_m": slip, "max_sole_center_height_error_m": height,
                }
    measured = clip_world(target, clip)
    residual = {joint: float(np.linalg.norm(measured[:, index[joint], :3, 3] - points, axis=1).max())
                for joint, points in requested.items()}
    return clip, times, {"role_map": mapping, "rest_scale": scale, "foot_target_error_m": residual,
                         "ground_from_bind_m": ground if patches else None,
                         "sole_target_error_m": pad_error,
                         "max_reach_adjustment_m": float(drop.max()),
                         **({"grounded_walk": walk} if walk else {}),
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


def audit_body_tracks(animation, rig):
    """Re-read the aligned body's baked local channels, including every key midpoint.

    Handling adds another skin with its own finger drivers. Only the original
    body's joint graph has the bind and limits in this ArticulationSpec.
    """
    doc = animation.doc
    body = dict(doc, skins=doc.get("skins", [])[:1])
    nodes = _binding(body, animation.blob, rig)
    grid = animation.grid
    times = np.sort(np.r_[grid, (grid[:-1]+grid[1:])*.5])
    # Keys may be irregular. The spatial audit is independent of fps.
    clip = MotionClip.rest(rig, frames=len(times))
    clip.translations = np.zeros((len(times), len(rig.joints), 3))
    for i, joint in enumerate(rig.joints):
        node = nodes[joint.joint_id]
        if (node, "scale") in animation.tracks:
            raise ValueError(f"{joint.joint_id}: scaled body joints are unsupported")
        clip.rotations[:, i] = animation.sample(node, "rotation", times, (0., 0., 0., 1.))
        offset = animation.sample(node, "translation", times, joint.translation) - np.asarray(joint.translation)
        if joint.parent_id is None:
            clip.root_translation[:] = offset
        else:
            clip.translations[:, i] = offset
    report = audit_dof(rig, clip)
    for row in report["joints"]:
        if row["first_bad_frame"] is not None:
            row["first_bad_s"] = float(times[row["first_bad_frame"]])
    return dict(report, evidence="GLB body keys and midpoints", keys=len(grid))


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
    if program.tracks:
        anim["extras"]["tracks"] = [t.model_dump(mode="json") for t in program.tracks]
    if program.motion is not None:
        anim["extras"]["weapon_motion"] = program.motion.model_dump(mode="json")
    if any(p.gait for p in program.phases):
        anim["extras"]["gaits"] = {p.id:p.gait.model_dump() for p in program.phases if p.gait}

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


def append_motion(program: Program, source: bytes, rig: ArticulationSpec, clip: MotionClip, *, reconstruction=None):
    """Pin the original D2 input for reference builds and the supplied skin for direct transfers."""
    if reconstruction is None:
        program.require_unscored()
    else:
        from .controls import check_backend
        check_backend(program, "reference")
    reference = source if reconstruction is None else reconstruction
    if program.reference_sha256 and program.reference_sha256 != digest(reference):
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
    program.require_unscored()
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
