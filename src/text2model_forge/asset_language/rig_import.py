"""Read an existing glTF skin into the aligned solver without rewriting its bind pose."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..articulation.contracts import ArticulationSpec, Joint
from ..articulation.motion import clip_world, matrix_to_quat, quat_to_matrix
from ..articulation.skeletons import normalize_bone_name

# glTF is Y up, with front +Z. The articulation kernel is Z up, front -Y.
BASIS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _node_matrix(node):
    if "matrix" in node:
        matrix = np.asarray(node["matrix"], dtype=float).reshape(4, 4).T
    else:
        matrix = np.eye(4)
        matrix[:3, :3] = quat_to_matrix(
            np.asarray(node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
        ) * node.get("scale", [1.0, 1.0, 1.0])
        matrix[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
    if not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("invalid affine node transform")
    return matrix


def _world_matrices(nodes):
    parents = {}
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            if child in parents or not 0 <= child < len(nodes):
                raise ValueError("invalid or shared GLB node")
            parents[child] = i
    local = [_node_matrix(node) for node in nodes]
    world = {}
    pending = set(range(len(nodes)))
    while pending:
        ready = [i for i in pending if i not in parents or parents[i] in world]
        if not ready:
            raise ValueError("GLB node hierarchy has a cycle")
        for i in ready:
            world[i] = world[parents[i]] @ local[i] if i in parents else local[i]
        pending.difference_update(ready)
    return parents, np.stack([world[i] for i in range(len(nodes))])


def _roles(name):
    """Use established creature bone conventions, without inventing unknown anatomy."""
    core = name.lower().replace("-", "_").replace(".", "_")
    if core in {"hips", "pelvis"}:
        return "pelvis", None, "c"
    side = core[-1] if re.search(r"_[lr]$", core) else None
    for limb in ("front", "back"):
        if side and re.match(
            rf"{limb}_(leg|thigh|upper_leg|lower_leg|calf|ankle|foot|toes?)(_|$)", core
        ):
            semantic = (
                f"{limb}_foot_{side}"
                if re.fullmatch(rf"{limb}_(?:leg_)?foot_[lr]", core)
                else core
            )
            return semantic, f"{limb}_leg_{side}", side
    if side and re.fullmatch(
        r"(?:wing_(?:\d+|shoulder|upper|fore|hand|tip)|shoulder)_[lr]", core
    ):
        return core, f"wing_{side}", side
    if re.fullmatch(r"(?:spine|neck)_?\d+", core):
        return core, "neck", "c"
    if re.fullmatch(r"tail_(?:\d+|tip)", core):
        return core, "tail", "c"
    semantic = normalize_bone_name(name)
    return semantic, None, side or ("c" if semantic else None)


def _proper_rotation(matrices):
    u, scales, vt = np.linalg.svd(matrices)
    rotations = u @ vt
    # Exported Blender rigs can contain tiny numerical scale drift. Larger scales
    # and reflections need a different solver because they change skin geometry.
    if np.any(np.linalg.det(rotations) < 0) or np.max(np.abs(scales - 1.0)) > 1e-4:
        raise ValueError("skin has scaled or reflected bind frames")
    return rotations


@dataclass
class ImportedRig:
    spec: ArticulationSpec
    nodes: dict[str, int]
    parents: dict[int, int]
    world: np.ndarray
    rotations: dict[int, np.ndarray]
    bind_error: float

    def tracks(self, clip):
        """Translate solved world-aligned deltas back into the original local frames."""
        pose = clip_world(self.spec, clip)
        deltas = BASIS.T @ pose[:, :, :3, :3] @ BASIS
        original = np.stack(
            [self.rotations[self.nodes[j.joint_id]] for j in self.spec.joints]
        )
        desired = deltas @ original
        index = {j.joint_id: i for i, j in enumerate(self.spec.joints)}
        for i, joint in enumerate(self.spec.joints):
            node = self.nodes[joint.joint_id]
            outer = self.parents.get(node)
            parent_rotation = (
                desired[:, index[joint.parent_id]]
                if joint.parent_id
                else self.rotations.get(outer, np.eye(3))
            )
            rotation = matrix_to_quat(
                np.swapaxes(parent_rotation, -1, -2) @ desired[:, i]
            )
            translation = None
            if joint.parent_id is None:
                parent_world = self.world[outer] if outer is not None else np.eye(4)
                positions = pose[:, i, :3, 3] @ BASIS
                translation = (positions - parent_world[:3, 3]) @ np.linalg.inv(
                    parent_world[:3, :3]
                ).T
            yield joint.joint_id, rotation, translation


def read_rig(doc, blob, source_sha256, read_view):
    """Derive a rig only when its skin, hierarchy, and named body roles are measurable."""
    if len(doc.get("skins", [])) != 1:
        raise ValueError("expected one skin for automatic transfer")
    skin, nodes = doc["skins"][0], doc["nodes"]
    parents, world = _world_matrices(nodes)
    joint_nodes = skin["joints"]
    names = [nodes[i].get("name") for i in joint_nodes]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("skin joints need unique names")
    named = dict(zip(joint_nodes, names))
    if any("matrix" in nodes[i] for i in joint_nodes):
        raise ValueError("matrix joints need TRS conversion before animation")
    binds = (
        read_view(doc, blob, skin["inverseBindMatrices"], 16)
        .reshape(-1, 4, 4)
        .transpose(0, 2, 1)
    )
    error = float(np.max(np.abs(world[joint_nodes] @ binds - np.eye(4))))
    if error > 1e-4:
        raise ValueError(f"skin rest pose differs from its inverse binds ({error:.6g})")
    needed = set(joint_nodes) | {parents[i] for i in joint_nodes if i in parents}
    rotations = {
        i: r
        for i, r in zip(sorted(needed), _proper_rotation(world[sorted(needed), :3, :3]))
    }
    # Skin joints may sit under a static armature object. A helper between two
    # deforming joints would need its own animation track, so reject that case.
    joints = []
    for i in joint_nodes:
        parent = parents.get(i)
        if parent not in named:
            ancestor = parent
            while ancestor in parents:
                ancestor = parents[ancestor]
                if ancestor in named:
                    raise ValueError("unbound helper inside the skin hierarchy")
            parent = None
        semantic, group, side = _roles(named[i])
        position = world[i, :3, 3] - (
            world[parent, :3, 3] if parent is not None else 0.0
        )
        joints.append(
            Joint(
                joint_id=named[i],
                parent_id=named.get(parent),
                kind="ball",
                translation=tuple(BASIS @ position),
                rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                semantic=semantic,
                side=side,
                group=group,
                confidence=0.8 if group or semantic else 0.4,
            )
        )
    groups = {joint.group for joint in joints}
    quadruped = {f"{limb}_leg_{side}" for limb in ("front", "back") for side in ("l", "r")} <= groups
    winged = {"wing_l", "wing_r"} <= groups
    family = "dragon" if quadruped and winged else "quadruped" if quadruped else "discovered"
    spec = ArticulationSpec(
        source_sha256=source_sha256,
        family=family,
        coordinate_system="right-handed z-up metres, front -y",
        joints=joints,
    )
    return ImportedRig(
        spec, dict(zip(names, joint_nodes)), parents, world, rotations, error
    )
