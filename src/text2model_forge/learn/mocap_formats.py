from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ..articulation.contracts import ArticulationSpec, Joint
from ..articulation.motion import MotionClip, matrix_to_quat

ChannelKind = Literal["position", "rotation"]
Channel = tuple[str, ChannelKind]


@dataclass
class _BvhNode:
    joint_id: str
    source_name: str
    parent_id: str | None
    offset: tuple[float, float, float]
    channels: list[Channel]


@dataclass(frozen=True)
class MocapMotion:
    spec: ArticulationSpec
    clip: MotionClip
    coordinate_system: str
    joint_ids_by_source_name: dict[str, str]


class _BvhParser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.used_ids: set[str] = set()

    def parse(self) -> tuple[list[_BvhNode], int, float]:
        if self._peek() == "hierarchy":
            self._next()

        nodes: list[_BvhNode] = []
        while self._peek() not in {"motion", ""}:
            token = self._next()
            low = self._keyword(token)
            if low == "root":
                if any(node.parent_id is None for node in nodes):
                    raise ValueError("BVH hierarchy must have one root")
                nodes.extend(self._parse_joint(self._next(), None))
            elif low == "joint":
                raise ValueError("BVH top-level JOINT nodes are not supported")
            elif low == "end":
                self._expect("site")
                self._skip_end_site()
            else:
                raise ValueError(f"unexpected BVH token: {token}")

        self._expect("motion")
        if self._next_keyword() not in {"frame", "frames"}:
            raise ValueError("expected BVH frame count")
        frames = int(self._next())
        time_keyword = self._next_keyword()
        if time_keyword == "frame":
            time_keyword = self._next_keyword()
        if time_keyword not in {"time", "frame_time", "frametime"}:
            raise ValueError("expected BVH frame time")
        frame_time = float(self._next())
        if frames < 1:
            raise ValueError("BVH motion must have at least one frame")
        if not math.isfinite(frame_time) or frame_time <= 0:
            raise ValueError("BVH frame time must be positive")
        return nodes, frames, frame_time

    def _parse_joint(self, source_name: str, parent_id: str | None) -> list[_BvhNode]:
        joint_id = self._unique_joint_id(source_name)
        offset = (0.0, 0.0, 0.0)
        channels: list[Channel] = []
        children: list[_BvhNode] = []

        self._expect("{")
        while True:
            if self.pos >= len(self.tokens):
                raise ValueError("unterminated BVH joint")
            token = self.tokens[self.pos]
            self.pos += 1
            if token == "}":
                break
            low = self._keyword(token)
            if low == "offset":
                offset = (float(self._next()), float(self._next()), float(self._next()))
            elif low == "channels":
                count = int(self._next())
                for _ in range(count):
                    channels.append(self._parse_channel(self._next()))
            elif low == "joint":
                children.extend(self._parse_joint(self._next(), joint_id))
            elif low == "end":
                self._expect("site")
                self._skip_end_site()
            else:
                raise ValueError(f"unexpected BVH token in joint {source_name}: {token}")

        node = _BvhNode(
            joint_id=joint_id,
            source_name=source_name,
            parent_id=parent_id,
            offset=offset,
            channels=channels,
        )
        return [node, *children]

    def _skip_end_site(self) -> None:
        self._expect("{")
        while True:
            token = self._next()
            if token == "}":
                return
            low = self._keyword(token)
            if low == "offset":
                float(self._next())
                float(self._next())
                float(self._next())
            elif low == "channels":
                for _ in range(int(self._next())):
                    self._next()
            else:
                raise ValueError(f"unexpected BVH token in End Site: {token}")

    def _parse_channel(self, token: str) -> Channel:
        channel = token.lower()
        axis = channel[0]
        kind = channel[1:]
        if axis not in {"x", "y", "z"} or kind not in {"position", "rotation"}:
            raise ValueError(f"unsupported BVH channel: {token}")
        return (axis, kind)  # type: ignore[return-value]

    def _unique_joint_id(self, source_name: str) -> str:
        base = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_name).strip("_") or "joint"
        candidate = base
        suffix = 2
        while candidate in self.used_ids:
            candidate = f"{base}_{suffix}"
            suffix += 1
        self.used_ids.add(candidate)
        return candidate

    def _peek(self) -> str:
        return self._keyword(self.tokens[self.pos]) if self.pos < len(self.tokens) else ""

    def _keyword(self, token: str) -> str:
        return token.rstrip(":").lower()

    def _next_keyword(self) -> str:
        return self._keyword(self._next())

    def _next(self) -> str:
        if self.pos >= len(self.tokens):
            raise ValueError("unexpected end of BVH file")
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def _expect(self, value: str) -> None:
        token = self._next()
        if self._keyword(token) != value.lower():
            raise ValueError(f"expected BVH token {value!r}, got {token!r}")


def read_bvh(
    path: Path | str,
    *,
    source_sha256: str | None = None,
    family: str = "humanoid",
    coordinate_system: str | None = None,
    scale: float = 0.01,
    source: str | None = None,
    clip_name: str | None = None,
) -> MocapMotion:
    """Read a BVH file into the repository's motion and articulation contracts."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    digest = source_sha256 or hashlib.sha256(file_path.read_bytes()).hexdigest()
    parser = _BvhParser(_tokenize(text))
    nodes, frames, frame_time = parser.parse()

    if sum(node.parent_id is None for node in nodes) != 1:
        raise ValueError("BVH hierarchy must have one root")
    # Child joints may carry position channels (Vicon and Motive exports write the bone offset into every frame).
    # They are accepted only when they repeat the OFFSET within 1% of the bone's length (reviewer, 6 December:
    # Adult2Child's stay within 0.00005 cm); a joint that really translates is refused, as before.
    child_positions = {index for index, node in enumerate(nodes)
                       if node.parent_id is not None and any(kind == "position" for _, kind in node.channels)}

    values = _motion_values(parser.tokens[parser.pos:])
    channel_count = sum(len(node.channels) for node in nodes)
    expected = frames * channel_count
    if len(values) < expected:
        raise ValueError(f"BVH motion has {len(values)} values, expected at least {expected}")
    if len(values) > expected:
        raise ValueError(f"BVH motion has {len(values)} values, expected at most {expected}")

    joint_specs: list[Joint] = []
    for node in nodes:
        has_rotation = any(kind == "rotation" for _, kind in node.channels)
        joint_specs.append(
            Joint(
                joint_id=node.joint_id,
                parent_id=node.parent_id,
                kind="ball" if has_rotation else "fixed",
                translation=tuple(value * scale for value in node.offset),
                rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                confidence=1.0,
            )
        )

    spec = ArticulationSpec(
        source_sha256=digest,
        family=family,
        coordinate_system=coordinate_system or "right-handed y-up (BVH)",
        joints=joint_specs,
    )

    joint_ids = [node.joint_id for node in nodes]
    rotations = np.zeros((frames, len(joint_ids), 4), dtype=np.float64)
    rotations[..., 3] = 1.0
    root_translation = np.zeros((frames, 3), dtype=np.float64)
    value_index = 0

    child_drift = {index: 0.0 for index in child_positions}
    for frame in range(frames):
        root_position = {"x": 0.0, "y": 0.0, "z": 0.0}
        for node_index, node in enumerate(nodes):
            rotation_axes: list[str] = []
            rotation_values: list[float] = []
            for axis, kind in node.channels:
                value = values[value_index]
                value_index += 1
                if kind == "position" and node_index in child_positions:
                    offset = node.offset["xyz".index(axis)]
                    child_drift[node_index] = max(child_drift[node_index], abs(value - offset))
                elif kind == "position":
                    root_position[axis] = value * scale
                else:
                    rotation_axes.append(axis)
                    rotation_values.append(value)
            if rotation_axes:
                rotations[frame, node_index] = _euler_quat(rotation_axes, rotation_values)
        root_translation[frame] = (root_position["x"], root_position["y"], root_position["z"])

    for node_index, drift in child_drift.items():
        length = float(np.linalg.norm(nodes[node_index].offset))
        if drift > max(0.01 * length, 1e-6):
            raise ValueError(f"BVH child position channels move: {nodes[node_index].joint_id} drifts {drift:.4g} from its "
                             f"offset (bone {length:.4g}); translating joints are not supported")

    clip = MotionClip(
        fps=1.0 / frame_time,
        joint_ids=joint_ids,
        rotations=rotations,
        root_translation=root_translation,
        name=clip_name or file_path.stem,
        source=source or str(file_path),
        licence="unknown",
    )

    return MocapMotion(
        spec=spec,
        clip=clip,
        coordinate_system=spec.coordinate_system,
        joint_ids_by_source_name={node.source_name: node.joint_id for node in nodes},
    )


CMU_SCALE = (1.0 / 0.45) * 2.54 / 100.0

# Semantic names for CMU's ASF bones. Each joint sits at the start of its segment (the pivot that
# segment's rotation turns about), so ``lfemur`` is the hip and ``ltibia`` the knee. Where CMU has
# two segments for one Forge joint, the second carries no name.
ASF_SEMANTICS: dict[str, str | None] = {
    "root": "pelvis", "lhipjoint": None, "rhipjoint": None, "lfemur": "thigh_l", "rfemur": "thigh_r",
    "ltibia": "calf_l", "rtibia": "calf_r", "lfoot": "foot_l", "rfoot": "foot_r", "ltoes": "toe_l", "rtoes": "toe_r",
    "lowerback": "spine_01", "upperback": "spine_02", "thorax": "chest", "lowerneck": "neck", "upperneck": None,
    "head": "head", "lclavicle": "clavicle_l", "rclavicle": "clavicle_r", "lhumerus": "upper_arm_l",
    "rhumerus": "upper_arm_r", "lradius": "lower_arm_l", "rradius": "lower_arm_r", "lwrist": None, "rwrist": None,
    "lhand": "hand_l", "rhand": "hand_r", "lfingers": None, "rfingers": None, "lthumb": None, "rthumb": None,
}

_ROOT_CHANNEL_MAP = {
    "tx": ("x", "position"),
    "ty": ("y", "position"),
    "tz": ("z", "position"),
    "rx": ("x", "rotation"),
    "ry": ("y", "rotation"),
    "rz": ("z", "rotation"),
}


@dataclass(frozen=True)
class AsfBone:
    source_name: str
    direction: tuple[float, float, float]
    length: float
    axis_angles: tuple[float, float, float]
    axis_order: str
    dof_order: tuple[str, ...]


@dataclass(frozen=True)
class AsfRig:
    spec: ArticulationSpec
    source_sha256: str
    coordinate_system: str
    joint_ids_by_source_name: dict[str, str]
    root_joint_id: str
    root_channels: tuple[tuple[str, str], ...]
    root_axis_angles: tuple[float, float, float]
    root_axis_order: str
    bones: dict[str, AsfBone]
    scale: float


def read_asf(
    path: Path | str,
    *,
    source_sha256: str | None = None,
    family: str = "humanoid",
    coordinate_system: str = "right-handed y-up (ASF/AMC)",
    scale: float | None = None,
) -> AsfRig:
    """Parse a CMU/Acclaim ASF rig without animation."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    digest = source_sha256 or hashlib.sha256(file_path.read_bytes()).hexdigest()
    sections = _asf_sections(text)
    if "root" not in sections or "bonedata" not in sections:
        raise ValueError("ASF file needs :root and :bonedata sections")

    length_unit = 0.45
    for parts in sections.get("units", []):
        if parts and parts[0].lower() == "length" and len(parts) > 1:
            length_unit = float(parts[1])
    resolved_scale = scale if scale is not None else ((1.0 / length_unit) * 2.54 / 100.0 if length_unit else CMU_SCALE)

    root_channels: tuple[tuple[str, str], ...] = ()
    root_axis_angles = (0.0, 0.0, 0.0)
    root_axis_order = "XYZ"
    root_position = (0.0, 0.0, 0.0)
    for parts in sections["root"]:
        if not parts:
            continue
        key = parts[0].lower()
        if key == "order":
            root_channels = tuple(_ROOT_CHANNEL_MAP[token.lower()] for token in parts[1:])
        elif key == "axis":
            root_axis_angles, root_axis_order = _parse_asf_axis(parts[1:])
        elif key == "position" and len(parts) >= 4:
            root_position = (float(parts[1]), float(parts[2]), float(parts[3]))
    if not root_channels:
        root_channels = (("x", "position"), ("y", "position"), ("z", "position"),
                         ("x", "rotation"), ("y", "rotation"), ("z", "rotation"))

    bone_records = _parse_asf_bones(sections.get("bonedata", []))
    if not bone_records:
        raise ValueError("ASF :bonedata section has no bones")

    source_to_joint: dict[str, str] = {"root": "root"}
    used_ids: set[str] = {"root"}
    for bone in bone_records:
        source_name = str(bone["name"])
        source_to_joint[source_name] = _unique_joint_id(source_name, used_ids)

    hierarchy = _parse_asf_hierarchy(sections.get("hierarchy", []))
    parent_by_joint: dict[str, str] = {}
    for parent_source, children in hierarchy:
        if parent_source not in source_to_joint:
            raise KeyError(f"ASF hierarchy names unknown parent bone {parent_source!r}")
        parent_id = source_to_joint[parent_source]
        for child_source in children:
            if child_source not in source_to_joint:
                raise KeyError(f"ASF hierarchy names unknown child bone {child_source!r}")
            child_id = source_to_joint[child_source]
            if child_id in parent_by_joint:
                raise ValueError(f"ASF bone {child_source!r} has more than one parent")
            parent_by_joint[child_id] = parent_id

    # Acclaim FK turns segment X about its own start, so joint X sits where segment X starts: its
    # translation is the parent segment's vector (zero under the root), and each leaf segment gets a
    # fixed tip joint at its end. (Placing joint X at segment X's end made every rotation turn the
    # next segment: locked thighs, T-posed upper arms.)
    segment_vectors: dict[str, tuple[float, float, float]] = {}
    for bone_record in bone_records:
        direction = bone_record.get("direction", (0.0, 0.0, 0.0))
        length = float(bone_record.get("length", 0.0))
        segment_vectors[source_to_joint[str(bone_record["name"])]] = tuple(
            float(component) * length * resolved_scale for component in direction)
    has_children = set(parent_by_joint.values())

    joints: list[Joint] = []
    bones: dict[str, AsfBone] = {}
    for source_name, joint_id in source_to_joint.items():
        if joint_id == "root":
            joint = Joint(
                joint_id="root",
                parent_id=None,
                kind="ball" if any(kind == "rotation" for _, kind in root_channels) else "fixed",
                translation=tuple(value * resolved_scale for value in root_position),
                rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                semantic="pelvis",
                group="root",
                side="c",
                confidence=1.0,
            )
            joints.append(joint)
            continue

        bone_record = next(record for record in bone_records if str(record["name"]) == source_name)
        direction = bone_record.get("direction", (0.0, 0.0, 0.0))
        length = float(bone_record.get("length", 0.0))
        dof_order = tuple(str(value).lower() for value in bone_record.get("dof_order", ()))
        axis_angles, axis_order = bone_record.get("axis_angles", (0.0, 0.0, 0.0)), bone_record.get("axis_order", "XYZ")
        bones[source_name] = AsfBone(
            source_name=source_name,
            direction=(float(direction[0]), float(direction[1]), float(direction[2])),
            length=length,
            axis_angles=axis_angles,
            axis_order=axis_order,
            dof_order=dof_order,
        )
        if joint_id in parent_by_joint:
            parent_id: str | None = parent_by_joint[joint_id]
        else:
            parent_id = None
        if joint_id != "root" and parent_id is None:
            raise ValueError(f"ASF bone {source_name!r} is not attached to the hierarchy")
        semantic = (ASF_SEMANTICS[source_name.lower()] if source_name.lower() in ASF_SEMANTICS
                    else _normalize_source_semantic(source_name))
        joints.append(
            Joint(
                joint_id=joint_id,
                parent_id=parent_id,
                kind="ball" if dof_order else "fixed",
                translation=(0.0, 0.0, 0.0) if parent_id == "root" else segment_vectors[parent_id],
                rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                semantic=semantic,
                side=_source_side(source_name),
                confidence=1.0,
            )
        )
        if joint_id not in has_children:
            joints.append(
                Joint(
                    joint_id=_unique_joint_id(f"{joint_id}_end", used_ids),
                    parent_id=joint_id,
                    kind="fixed",
                    translation=segment_vectors[joint_id],
                    rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                    side=_source_side(source_name),
                    confidence=1.0,
                )
            )

    spec = ArticulationSpec(
        source_sha256=digest,
        family=family,
        coordinate_system=coordinate_system,
        joints=joints,
    )
    return AsfRig(
        spec=spec,
        source_sha256=digest,
        coordinate_system=spec.coordinate_system,
        joint_ids_by_source_name=dict(source_to_joint),
        root_joint_id="root",
        root_channels=root_channels,
        root_axis_angles=root_axis_angles,
        root_axis_order=root_axis_order,
        bones=bones,
        scale=resolved_scale,
    )


def read_amc(
    path: Path | str,
    asf: AsfRig | Path | str,
    fps: float,
    *,
    source_sha256: str | None = None,
    source: str | None = None,
    clip_name: str | None = None,
) -> MocapMotion:
    """Read a CMU/Acclaim AMC animation against a parsed ASF rig."""
    file_path = Path(path)
    rig = asf if isinstance(asf, AsfRig) else read_asf(asf)
    digest = source_sha256 or hashlib.sha256(file_path.read_bytes()).hexdigest()
    frames_values = _parse_amc_values(file_path.read_text(encoding="utf-8", errors="replace"))
    if not frames_values:
        raise ValueError("AMC file has no motion frames")

    spec = rig.spec
    joint_index = {joint.joint_id: index for index, joint in enumerate(spec.joints)}
    source_to_joint = rig.joint_ids_by_source_name
    rotations = np.zeros((len(frames_values), len(spec.joints), 4), dtype=np.float64)
    rotations[..., 3] = 1.0
    root_translation = np.zeros((len(frames_values), 3), dtype=np.float64)

    for frame, raw_values in enumerate(frames_values):
        values = {str(name).lower(): list(vals) for name, vals in raw_values.items()}
        root_values = values.get("root", [])
        if root_values:
            if len(root_values) != len(rig.root_channels):
                raise ValueError(f"AMC root has {len(root_values)} values, expected {len(rig.root_channels)}")
            root_position = {"x": 0.0, "y": 0.0, "z": 0.0}
            root_rotation_values: list[float] = []
            root_rotation_axes: list[str] = []
            for (axis, kind), value in zip(rig.root_channels, root_values):
                if kind == "position":
                    root_position[axis] = float(value) * rig.scale
                else:
                    root_rotation_axes.append(axis)
                    root_rotation_values.append(float(value))
            root_translation[frame] = (root_position["x"], root_position["y"], root_position["z"])
            rotations[frame, joint_index[rig.root_joint_id]] = matrix_to_quat(
                _asf_local_rotation(rig.root_axis_angles, rig.root_axis_order, root_rotation_axes, root_rotation_values)
            )

        for source_name, bone in rig.bones.items():
            bone_values = values.get(source_name.lower(), [])
            if not bone_values and bone.dof_order:
                bone_values = [0.0] * len(bone.dof_order)
            if len(bone_values) != len(bone.dof_order):
                raise ValueError(
                    f"AMC bone {source_name!r} has {len(bone_values)} values, expected {len(bone.dof_order)}"
                )
            axes = [axis[-1] for axis in bone.dof_order if len(axis) > 1]
            if axes:
                joint_id = source_to_joint[source_name]
                rotations[frame, joint_index[joint_id]] = matrix_to_quat(
                    _asf_local_rotation(bone.axis_angles, bone.axis_order, axes, bone_values)
                )

    clip = MotionClip(
        fps=float(fps),
        joint_ids=[joint.joint_id for joint in spec.joints],
        rotations=rotations,
        root_translation=root_translation,
        name=clip_name or file_path.stem,
        source=source or str(file_path),
        licence="unknown",
    )
    return MocapMotion(
        spec=spec,
        clip=clip,
        coordinate_system=spec.coordinate_system,
        joint_ids_by_source_name=source_to_joint,
    )


def _asf_sections(text: str) -> dict[str, list[list[str]]]:
    sections: dict[str, list[list[str]]] = {}
    current: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(":"):
            current = line[1:].strip().lower().split()[0] if len(line) > 1 else ""
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line.split())
    return sections


def _parse_asf_axis(parts: list[str]) -> tuple[tuple[float, float, float], str]:
    angles: list[float] = []
    order = "XYZ"
    for token in parts:
        try:
            if len(angles) < 3:
                angles.append(float(token))
        except ValueError:
            if len(angles) == 3:
                order = token
    return tuple(angles + [0.0] * (3 - len(angles))), order


def _parse_asf_bones(lines: list[list[str]]) -> list[dict[str, object]]:
    bones: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    for parts in lines:
        if not parts:
            continue
        key = parts[0].lower()
        if key == "begin":
            current = {}
        elif key == "end":
            if current is not None:
                bones.append(current)
            current = None
        elif current is not None:
            if key == "name" and len(parts) > 1:
                current["name"] = parts[1]
            elif key == "id" and len(parts) > 1:
                current["id"] = parts[1]
            elif key == "direction" and len(parts) >= 4:
                current["direction"] = (float(parts[1]), float(parts[2]), float(parts[3]))
            elif key == "length" and len(parts) > 1:
                current["length"] = float(parts[1])
            elif key == "axis":
                angles, order = _parse_asf_axis(parts[1:])
                current["axis_angles"] = angles
                current["axis_order"] = order
            elif key == "dof":
                current["dof_order"] = tuple(token.lower() for token in parts[1:])
    return bones


def _parse_asf_hierarchy(lines: list[list[str]]) -> list[tuple[str, list[str]]]:
    result: list[tuple[str, list[str]]] = []
    for parts in lines:
        if not parts or parts[0].lower() in {"begin", "end"}:
            continue
        result.append((parts[0], parts[1:]))
    return result


def _parse_amc_values(text: str) -> list[dict[str, list[float]]]:
    frames: list[dict[str, list[float]]] = []
    current: dict[str, list[float]] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0].startswith(":"):
            continue
        if len(parts) == 1:
            try:
                int(parts[0])
            except ValueError as exc:
                raise ValueError(f"expected AMC frame number, got {parts[0]!r}") from exc
            if current is not None:
                frames.append(current)
            current = {}
        elif current is None:
            raise ValueError("AMC motion values appeared before the first frame number")
        else:
            current[parts[0]] = [float(value) for value in parts[1:]]
    if current is not None:
        frames.append(current)
    return frames


def _asf_local_rotation(
    axis_angles: tuple[float, float, float],
    axis_order: str,
    dof_axes: list[str],
    dof_values: list[float],
) -> np.ndarray:
    motion = _euler_matrix(dof_axes, [math.radians(float(value)) for value in dof_values])
    if not any(abs(float(angle)) > 1e-12 for angle in axis_angles):
        return motion
    correction = _euler_matrix(axis_order.lower(), [math.radians(float(angle)) for angle in axis_angles])
    return correction @ motion @ correction.T


def _euler_matrix(axes: list[str] | tuple[str, ...], angles: list[float] | tuple[float, ...]) -> np.ndarray:
    """Acclaim ASF/AMC Euler angles: the listed axes turn in order about fixed axes.

    "rx ry rz" (or "axis ... XYZ") is Rz @ Ry @ Rx, the convention of the CMU viewer. BVH channels are
    the opposite (intrinsic, Rx @ Ry @ Rz) and use ``_euler_quat``. The two agree for one axis or small
    angles and differ badly at large ones: a CMU root turned (-10, 87, -31) degrees tumbles upside down
    under the BVH order.
    """
    matrix = np.eye(3, dtype=np.float64)
    for axis, angle in zip(axes, angles):
        matrix = _axis_angle_matrix(axis, float(angle)) @ matrix
    return matrix


def _unique_joint_id(source_name: str, used_ids: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(source_name)).strip("_") or "joint"
    candidate = base
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def _normalize_source_semantic(source_name: str) -> str | None:
    from ..articulation.skeletons import normalize_bone_name

    return normalize_bone_name(source_name)


def _source_side(source_name: str) -> str:
    text = str(source_name).lower()
    if text.startswith("l") and len(text) > 1 and not text.startswith("lower"):
        return "l"
    if text.startswith("r") and len(text) > 1:
        return "r"
    return "c"


def _tokenize(text: str) -> list[str]:
    stripped = re.sub(r"(?m)#.*$", "", text)
    stripped = re.sub(r"([{}])", r" \1 ", stripped)
    return stripped.split()


def _motion_values(tokens: list[str]) -> list[float]:
    values: list[float] = []
    for token in tokens:
        try:
            values.append(float(token))
        except ValueError as exc:
            raise ValueError(f"non-numeric BVH motion value: {token}") from exc
    return values


def _euler_quat(axes: list[str], angles: list[float]) -> np.ndarray:
    matrix = np.eye(3, dtype=np.float64)
    for axis, angle in zip(axes, angles):
        matrix = matrix @ _axis_angle_matrix(axis, math.radians(angle))
    return matrix_to_quat(matrix)


def _axis_angle_matrix(axis: str, angle: float) -> np.ndarray:
    unit = np.eye(3, dtype=np.float64)
    if axis == "x":
        c = math.cos(angle)
        s = math.sin(angle)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "y":
        c = math.cos(angle)
        s = math.sin(angle)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    if axis == "z":
        c = math.cos(angle)
        s = math.sin(angle)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    raise ValueError(f"unsupported rotation axis: {axis}")
