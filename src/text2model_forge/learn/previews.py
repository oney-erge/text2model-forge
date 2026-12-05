from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..articulation.contracts import ArticulationSpec, Joint
from ..articulation.motion import MotionClip, clip_world

_TARGET_IDENTITY = np.eye(3, dtype=np.float64)
_YUP_TO_TARGET = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
_ROT180_Z = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
_VIEWS = ("front", "side", "top")
_SIDE_COLOURS = {"l": "#1f6feb", "r": "#d1242f", "c": "#111111"}
_CONTACT_COLOUR = "#2ea043"
_ROOT_COLOUR = "#666666"
_GRID_COLOUR = "#d8d8d8"
_GROUND_COLOUR = "#8c8c8c"
_BAD_COLOUR = "#d1242f"
_BEHAVIOUR_LABEL = {
    "skin": 0,
    "static": 0,
    "rigid_held": 1,
    "rigid_mounted": 1,
    "rigid_jointed": 1,
    "cloth": 2,
    "rod": 2,
}


def motion_strip(
    window: Any,
    out_png: Path | str,
    *,
    frame_count: int = 6,
    title: str | None = None,
    dpi: int = 120,
) -> Path:
    plt = _pyplot()
    spec, clip = _motion_pair(window)
    indices = _select_indices(clip.frames, frame_count)
    positions = _motion_positions(spec, clip)
    selected = positions[indices]
    root = _root_positions(spec, positions)
    spacing = _grid_spacing(positions)
    bones = _bone_specs(spec)
    contacts = _contact_frames(clip, [joint.joint_id for joint in spec.joints])
    columns = len(indices)

    fig, axes = plt.subplots(3, columns, figsize=(2.45 * columns, 2.45 * 3), dpi=dpi, squeeze=False)
    for row, view in enumerate(_VIEWS):
        bounds = _view_bounds(view, selected, spacing)
        for column, frame_index in enumerate(indices):
            ax = axes[row, column]
            _draw_static(ax, view, bounds, spacing)
            _draw_root_path(ax, view, root[indices])
            _draw_forward_arrow(ax, view, root[frame_index], spacing)
            _draw_motion_frame(ax, view, positions[frame_index], frame_index, bones, contacts)
    fig.suptitle(title or f"{clip.name} · {spec.family}")
    fig.tight_layout()
    path = Path(out_png)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def motion_gif(
    window: Any,
    out_gif: Path | str,
    *,
    target_fps: float = 30.0,
    size_px: int = 320,
    title: str | None = None,
) -> Path:
    plt = _pyplot()
    func_animation, pillow_writer = _animation()
    spec, clip = _motion_pair(window)
    if abs(float(clip.fps) - float(target_fps)) > 1e-9:
        clip = clip.resampled(target_fps)
    positions = _motion_positions(spec, clip)
    root = _root_positions(spec, positions)
    spacing = _grid_spacing(positions)
    bones = _bone_specs(spec)
    contacts = _contact_frames(clip, [joint.joint_id for joint in spec.joints])
    views = ("front", "side")
    bounds = {view: _view_bounds(view, positions, spacing) for view in views}

    fig = plt.figure(figsize=(size_px * 2 / 100, size_px / 100), dpi=100)
    fig.suptitle(title or f"{clip.name} · {spec.family}")
    axes = [fig.add_subplot(1, 2, index + 1) for index in range(2)]
    for view, ax in zip(views, axes):
        _draw_static(ax, view, bounds[view], spacing)
        _draw_root_path(ax, view, root)

    def update(frame: int) -> list:
        for view, ax in zip(views, axes):
            ax.clear()
            _draw_static(ax, view, bounds[view], spacing)
            _draw_root_path(ax, view, root)
            _draw_motion_frame(ax, view, positions[frame], frame, bones, contacts)
        return []

    animation = func_animation(fig, update, frames=range(clip.frames), interval=1000 / clip.fps)
    path = Path(out_gif)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=pillow_writer(fps=clip.fps), dpi=100)
    plt.close(fig)
    return path


def skeleton_overlay(
    record: Mapping[str, Any] | Any,
    out_png: Path | str,
    *,
    title: str | None = None,
    max_surface_points: int = 4000,
    dpi: int = 120,
) -> Path:
    plt = _pyplot()
    spec = _record_spec(record)
    clip = _record_clip(record)
    coordinate_system = spec.coordinate_system if spec else _record_str(record, "coordinate_system")

    surface = _record_array(record, "points", "vertices", "surface_points", "surface")
    if surface is not None:
        surface = np.asarray(surface, dtype=np.float64).reshape(-1, 3)
        if len(surface) > max_surface_points:
            rng = np.random.default_rng(0)
            surface = surface[rng.choice(len(surface), size=max_surface_points, replace=False)]
    joints = _record_array(record, "joints")
    if joints is None and spec is not None:
        world = clip_world(spec, clip if clip is not None else MotionClip.rest(spec))
        joints = world[0, :, :3, 3]
    if joints is None:
        raise ValueError("skeleton_overlay needs joints, or a spec/clip record")
    joints = np.asarray(joints, dtype=np.float64).reshape(-1, 3)

    if surface is not None:
        surface = _transform(surface, coordinate_system)
    joints = _transform(joints, coordinate_system)
    bones = _record_bones(record, spec, len(joints))
    semantics = _record_semantics(record, spec, len(joints))
    labels = _record_array(record, "labels", "part", "behaviour", dtype=None)
    if labels is not None:
        labels = np.asarray(labels).reshape(-1)
    colours = _surface_colours(labels, plt=plt)

    all_points = joints if surface is None else np.vstack([surface, joints])
    spacing = _grid_spacing(all_points)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=dpi, squeeze=True)
    for ax, view in zip(axes, _VIEWS):
        bounds = _view_bounds(view, all_points, spacing)
        _draw_static(ax, view, bounds, spacing)
        if surface is not None:
            points = _view_points(view, surface)
            ax.scatter(points[:, 0], points[:, 1], s=1.0, c=colours, linewidths=0, zorder=1)
        joint_points = _view_points(view, joints)
        for parent, child in bones:
            ax.plot([joint_points[parent, 0], joint_points[child, 0]], [joint_points[parent, 1], joint_points[child, 1]],
                    color="#111111", lw=1.5, zorder=2)
        ax.scatter(joint_points[:, 0], joint_points[:, 1], s=14, c="#111111", zorder=3)
        for index, label in enumerate(semantics):
            if label and label != "<unnamed>":
                ax.text(joint_points[index, 0] + spacing * 0.12, joint_points[index, 1] + spacing * 0.12, str(label),
                        fontsize=7, zorder=4)
    fig.suptitle(title or _record_str(record, "name", "uuid") or "skeleton overlay")
    fig.tight_layout()
    path = Path(out_png)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def pair_strip(
    clean: Any,
    corrupted: Any,
    bad_frames: Any,
    out_png: Path | str,
    *,
    frame_count: int = 6,
    title: str | None = None,
    dpi: int = 120,
) -> Path:
    plt = _pyplot()
    clean_spec, clean_clip = _motion_pair(clean)
    bad_spec, bad_clip = _motion_pair(corrupted)
    indices = _select_indices(min(clean_clip.frames, bad_clip.frames), frame_count)
    clean_positions = _motion_positions(clean_spec, clean_clip)
    bad_positions = _motion_positions(bad_spec, bad_clip)
    clean_root = _root_positions(clean_spec, clean_positions)
    bad_root = _root_positions(bad_spec, bad_positions)
    spacing = _grid_spacing(np.vstack([clean_positions.reshape(-1, 3), bad_positions.reshape(-1, 3)]))
    clean_bones = _bone_specs(clean_spec)
    bad_bones = _bone_specs(bad_spec)
    clean_contacts = _contact_frames(clean_clip, [joint.joint_id for joint in clean_spec.joints])
    bad_contacts = _contact_frames(bad_clip, [joint.joint_id for joint in bad_spec.joints])
    bad = {int(value) for value in (bad_frames or ())}
    columns = len(indices)

    fig, axes = plt.subplots(2, columns, figsize=(2.45 * columns, 2.45 * 2), dpi=dpi, squeeze=False)
    for row, (view, positions, root, bones, contacts) in enumerate((
        ("front", clean_positions, clean_root, clean_bones, clean_contacts),
        ("front", bad_positions, bad_root, bad_bones, bad_contacts),
    )):
        row_positions = positions[indices]
        bounds = _view_bounds(view, row_positions, spacing)
        for column, frame_index in enumerate(indices):
            ax = axes[row, column]
            _draw_static(ax, view, bounds, spacing)
            _draw_root_path(ax, view, root[indices])
            _draw_forward_arrow(ax, view, root[frame_index], spacing)
            _draw_motion_frame(ax, view, positions[frame_index], frame_index, bones, contacts)
            if frame_index in bad:
                for spine in ax.spines.values():
                    spine.set_edgecolor(_BAD_COLOUR)
                    spine.set_linewidth(3)
                ax.set_title(f"frame {frame_index} BAD", color=_BAD_COLOUR, fontsize=9)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(out_png)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def mesh_render(
    record: Mapping[str, Any] | Any,
    out_dir: Path | str,
    *,
    blender: str | Path = "blender",
    size: int = 512,
    views: tuple[str, ...] = ("front", "left", "back", "three_quarter"),
    select: list[int] | None = None,
    overwrite: bool = False,
) -> Path:
    out = Path(out_dir)
    if out.exists():
        if not overwrite:
            raise ValueError("mesh_render output directory must be new")
        shutil.rmtree(out)
    npz_path = write_mesh_render_npz(record, out.parent / f"{out.name}_frames.npz")
    adapter = Path(__file__).resolve().parents[3] / "resources" / "adapters" / "articulation_render_frames.py"
    command = [
        str(blender),
        "--background",
        "--factory-startup",
        "--python",
        str(adapter),
        "--",
        "--frames",
        str(npz_path),
        "--out",
        str(out),
        "--size",
        str(int(size)),
        "--views",
        ",".join(views),
    ]
    if select is not None:
        command += ["--select", ",".join(str(int(frame)) for frame in select)]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "mesh render failed").strip())
    return out / "render.json"


def write_mesh_render_npz(record: Mapping[str, Any] | Any, npz_path: Path | str) -> Path:
    vertices = _record_array(record, "vertices", "rest", "points", "surface_points")
    if vertices is None:
        raise ValueError("mesh_render needs vertices")
    faces = _record_array(record, "faces", "triangles", dtype=int)
    if faces is None:
        raise ValueError("mesh_render needs faces")
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    spec = _record_spec(record)
    coordinate_system = spec.coordinate_system if spec else _record_str(record, "coordinate_system")
    rest = _transform(vertices, coordinate_system)
    labels = _mesh_labels(record, len(vertices))
    path = Path(npz_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rest=rest, faces=faces, frames=rest[None].copy(), labels=labels)
    return path


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _animation():
    from matplotlib.animation import FuncAnimation, PillowWriter

    return FuncAnimation, PillowWriter


def _as_spec(value: Any) -> ArticulationSpec | None:
    if isinstance(value, ArticulationSpec):
        return value
    if isinstance(value, dict):
        return ArticulationSpec.model_validate(value)
    if hasattr(value, "model_validate"):
        return value.model_validate(value)
    return None


def _as_clip(value: Any) -> MotionClip | None:
    if isinstance(value, MotionClip):
        return value
    if isinstance(value, Mapping) and "rotations" in value and "root_translation" in value:
        return MotionClip(
            fps=float(value.get("fps", 30)),
            joint_ids=[str(joint_id) for joint_id in value["joint_ids"]],
            rotations=value["rotations"],
            root_translation=value["root_translation"],
            translations=value.get("translations"),
            contacts=value.get("contacts"),
            contact_ids=[str(contact_id) for contact_id in value.get("contact_ids", [])],
            name=str(value.get("name", "clip")),
            source=str(value.get("source", "unknown")),
            licence=str(value.get("licence", "unknown")),
        )
    return None


def _motion_pair(value: Any) -> tuple[ArticulationSpec, MotionClip]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        spec = _as_spec(value[0])
        clip = _as_clip(value[1])
    else:
        spec = _as_spec(_get(value, "spec", "articulation"))
        clip = _as_clip(_get(value, "clip", "motion", "window"))
    if spec is None or clip is None:
        raise TypeError("preview renderers need an ArticulationSpec and MotionClip, or a record containing both")
    return spec, clip


def _get(record: Any, *keys: str) -> Any:
    for key in keys:
        if isinstance(record, Mapping) and key in record:
            return record[key]
        if hasattr(record, key):
            return getattr(record, key)
    return None


def _record_array(record: Any, *keys: str, dtype: Any = float) -> Any:
    value = _get(record, *keys)
    if value is None:
        return None
    return np.asarray(value, dtype=dtype)


def _record_str(record: Any, *keys: str, default: str = "") -> str:
    value = _get(record, *keys)
    return default if value is None else str(value)


def _record_spec(record: Any) -> ArticulationSpec | None:
    return _as_spec(_get(record, "spec", "articulation"))


def _record_clip(record: Any) -> MotionClip | None:
    return _as_clip(_get(record, "clip", "motion", "window"))


def _coordinate_matrix(coordinate_system: ArticulationSpec | str | None) -> np.ndarray:
    text = coordinate_system.coordinate_system if isinstance(coordinate_system, ArticulationSpec) else str(coordinate_system or "")
    low = text.lower()
    if re.search(r"\by[-\s]?up\b", low):
        return _YUP_TO_TARGET
    if re.search(r"\bz[-\s]?up\b", low):
        return _ROT180_Z if "front +y" in low else _TARGET_IDENTITY
    if "front +y" in low:
        return _ROT180_Z
    if "front +z" in low:
        return _YUP_TO_TARGET
    return _TARGET_IDENTITY


def _transform(points: np.ndarray, coordinate_system: ArticulationSpec | str | None) -> np.ndarray:
    matrix = _coordinate_matrix(coordinate_system)
    original = np.asarray(points, dtype=np.float64)
    shape = original.shape
    return (original.reshape(-1, 3) @ matrix.T).reshape(shape)


def _motion_positions(spec: ArticulationSpec, clip: MotionClip) -> np.ndarray:
    return _transform(clip_world(spec, clip)[..., :3, 3], spec.coordinate_system)


def _root_positions(spec: ArticulationSpec, positions: np.ndarray) -> np.ndarray:
    for index, joint in enumerate(spec.joints):
        if joint.parent_id is None:
            return positions[:, index]
    raise ValueError("the articulation spec has no root joint")


def _select_indices(frame_count: int, frame_count_requested: int | None) -> list[int]:
    frames = max(int(frame_count), 1)
    requested = max(int(frame_count_requested or 6), 1)
    count = min(requested, frames)
    if count <= 1:
        return [0]
    return [int(index) for index in np.unique(np.linspace(0, frames - 1, count, dtype=int))]


def _joint_side(joint: Joint) -> str:
    if joint.side in {"l", "r", "c"}:
        return joint.side
    text = " ".join(str(value) for value in (joint.joint_id, joint.semantic or "", joint.description or "")).lower()
    if re.search(r"(^|[^a-z0-9])right([^a-z0-9]|$)", text):
        return "r"
    if re.search(r"(^|[^a-z0-9])left([^a-z0-9]|$)", text):
        return "l"
    if re.search(r"(^|[^a-z0-9])l([^a-z0-9]|$)", text):
        return "l"
    if re.search(r"(^|[^a-z0-9])r([^a-z0-9]|$)", text):
        return "r"
    return "c"


def _bone_specs(spec: ArticulationSpec) -> list[tuple[int, int, str]]:
    index = {joint.joint_id: joint_index for joint_index, joint in enumerate(spec.joints)}
    bones = []
    for joint_index, joint in enumerate(spec.joints):
        if joint.parent_id is None:
            continue
        if joint.parent_id not in index:
            raise KeyError(f"unknown parent joint {joint.parent_id}")
        bones.append((index[joint.parent_id], joint_index, _SIDE_COLOURS[_joint_side(joint)]))
    return bones


def _contact_frames(clip: MotionClip, joint_ids: list[str]) -> dict[int, list[int]]:
    if clip.contacts is None or not clip.contact_ids:
        return {}

    def normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(value).lower())

    by_name: dict[str, list[int]] = {}
    for index, joint_id in enumerate(joint_ids):
        by_name.setdefault(normalize(joint_id), []).append(index)
    contacts_for_effector: dict[int, list[int]] = {}
    for effector_index, contact_id in enumerate(clip.contact_ids):
        normalized = normalize(contact_id)
        matches = list(by_name.get(normalized, []))
        if not matches:
            for name, indices in by_name.items():
                if len(normalized) >= 3 and normalized in name:
                    matches.extend(indices)
        contacts_for_effector[effector_index] = list(dict.fromkeys(matches))
    result: dict[int, list[int]] = {}
    for frame, contact_frame in enumerate(clip.contacts):
        for effector_index in np.flatnonzero(contact_frame):
            for joint_index in contacts_for_effector.get(int(effector_index), []):
                result.setdefault(frame, []).append(joint_index)
    return {frame: list(dict.fromkeys(indices)) for frame, indices in result.items()}


def _grid_spacing(points: np.ndarray) -> float:
    array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(array):
        return 1.0
    extents = array.max(axis=0) - array.min(axis=0)
    height = float(extents[2]) if np.isfinite(extents[2]) else 0.0
    fallback = float(np.nanmax(extents)) if np.isfinite(extents).any() else 1.0
    value = height if height > 1e-6 else fallback
    return max(float(value) * 0.25, 1e-6)


def _view_points(view: str, points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if view == "front":
        return np.stack([array[:, 0], array[:, 2]], axis=1)
    if view == "side":
        return np.stack([-array[:, 1], array[:, 2]], axis=1)
    return np.stack([array[:, 0], array[:, 1]], axis=1)


def _view_bounds(view: str, points: np.ndarray, spacing: float) -> tuple[float, float, float, float]:
    projected = _view_points(view, points).reshape(-1, 2)
    if not len(projected):
        return -1.0, 1.0, -1.0, 1.0
    min_x, min_y = projected.min(axis=0)
    max_x, max_y = projected.max(axis=0)
    if view != "top":
        min_y = min(float(min_y), 0.0)
    span_x = max(float(max_x - min_x), spacing)
    span_y = max(float(max_y - min_y), spacing)
    pad = max(span_x, span_y) * 0.08 + spacing * 0.25
    return float(min_x - pad), float(max_x + pad), float(min_y - pad), float(max_y + pad)


def _multiples(start: float, end: float, spacing: float) -> np.ndarray:
    if not np.isfinite(start) or not np.isfinite(end) or spacing <= 0:
        return np.array([])
    first = np.floor(start / spacing) * spacing
    last = np.ceil(end / spacing) * spacing
    return np.arange(first, last + spacing * 1e-6, spacing)


def _draw_static(ax, view: str, bounds: tuple[float, float, float, float], spacing: float) -> None:
    min_x, max_x, min_y, max_y = bounds
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal")
    if view == "front":
        ax.set_xlabel("x", fontsize=7)
        ax.set_ylabel("z", fontsize=7)
    elif view == "side":
        ax.set_xlabel("-y", fontsize=7)
        ax.set_ylabel("z", fontsize=7)
    else:
        ax.set_xlabel("x", fontsize=7)
        ax.set_ylabel("y", fontsize=7)
    for x in _multiples(min_x, max_x, spacing):
        ax.plot([x, x], [min_y, max_y], color=_GRID_COLOUR, lw=0.5, zorder=0)
    if view == "top":
        for y in _multiples(min_y, max_y, spacing):
            ax.plot([min_x, max_x], [y, y], color=_GRID_COLOUR, lw=0.5, zorder=0)
    else:
        ax.axhline(0, color=_GROUND_COLOUR, lw=0.8, zorder=0)
    ax.tick_params(labelsize=7)


def _draw_root_path(ax, view: str, root_positions: np.ndarray) -> None:
    points = _view_points(view, root_positions)
    if len(points) > 1:
        ax.plot(points[:, 0], points[:, 1], color=_ROOT_COLOUR, lw=1.0, linestyle=":", zorder=1)


def _draw_forward_arrow(ax, view: str, root_position: np.ndarray, spacing: float) -> None:
    point = _view_points(view, np.asarray([root_position], dtype=np.float64))[0]
    if view == "top":
        dx, dy = 0.0, -spacing
    elif view == "side":
        dx, dy = spacing, 0.0
    else:
        return
    ax.annotate("", xy=(point[0] + dx, point[1] + dy), xytext=(point[0], point[1]),
                arrowprops={"arrowstyle": "->", "color": _ROOT_COLOUR, "lw": 1.0, "shrinkA": 0, "shrinkB": 0})


def _draw_motion_frame(
    ax,
    view: str,
    frame_points: np.ndarray,
    frame_index: int,
    bones: list[tuple[int, int, str]],
    contacts: dict[int, list[int]],
) -> None:
    projected = _view_points(view, frame_points)
    for parent, child, colour in bones:
        if parent < len(projected) and child < len(projected):
            ax.plot([projected[parent, 0], projected[child, 0]], [projected[parent, 1], projected[child, 1]],
                    color=colour, lw=2.0, zorder=2)
    for joint_index in contacts.get(frame_index, []):
        if joint_index < len(projected):
            ax.scatter(projected[joint_index, 0], projected[joint_index, 1], s=22, color=_CONTACT_COLOUR, zorder=3)
    ax.set_title(f"frame {frame_index}", fontsize=9)


def _surface_colours(labels: np.ndarray | None, *, plt) -> np.ndarray | None:
    if labels is None:
        return None
    unique = np.unique(labels)
    cmap = plt.get_cmap("tab10")
    colours = {value: cmap(index % 10) for index, value in enumerate(unique)}
    return np.array([colours[value] for value in labels], dtype=object)


def _record_bones(record: Any, spec: ArticulationSpec | None, joint_count: int) -> list[tuple[int, int]]:
    if spec is not None:
        index = {joint.joint_id: joint_index for joint_index, joint in enumerate(spec.joints)}
        return [(index[joint.parent_id], joint_index) for joint_index, joint in enumerate(spec.joints)
                if joint.parent_id is not None and joint.parent_id in index and joint_index < joint_count]
    parents = _record_array(record, "parents", dtype=int)
    if parents is not None:
        return [(int(parent), index) for index, parent in enumerate(parents.reshape(-1))
                if int(parent) >= 0 and int(parent) < joint_count and index < joint_count]
    bones = _record_array(record, "bones", "edges", dtype=int)
    if bones is not None:
        return [(int(a), int(b)) for a, b in np.asarray(bones, dtype=int).reshape(-1, 2)
                if 0 <= int(a) < joint_count and 0 <= int(b) < joint_count]
    return []


def _record_semantics(record: Any, spec: ArticulationSpec | None, joint_count: int) -> list[str]:
    if spec is not None:
        return [(joint.semantic or joint.joint_id) for joint in spec.joints[:joint_count]]
    names = _get(record, "semantics", "joint_names", "clean_joint_names")
    if names is not None:
        return [str(value) for value in np.asarray(names).reshape(-1)[:joint_count]]
    vocab = _record_array(record, "joint_vocab", dtype=int)
    if vocab is not None:
        try:
            from .anatomy_data import VOCABULARY

            return [str(VOCABULARY[int(index)]) if 0 <= int(index) < len(VOCABULARY) else ""
                    for index in vocab.reshape(-1)[:joint_count]]
        except Exception:
            return []
    return []


def _mesh_labels(record: Any, vertex_count: int) -> np.ndarray:
    labels = _record_array(record, "labels", dtype=int)
    if labels is not None:
        labels = labels.reshape(-1)
        if len(labels) != vertex_count:
            raise ValueError("mesh_render labels must match the vertex count")
        return labels.astype(np.int64, copy=False)
    behaviour = _record_array(record, "behaviour", "vertex_behaviour", "part_behaviour", dtype=None)
    if behaviour is None:
        return np.zeros(vertex_count, dtype=np.int64)
    behaviour = np.asarray(behaviour).reshape(-1)
    if len(behaviour) != vertex_count:
        raise ValueError("mesh_render behaviour labels must match the vertex count")
    if behaviour.dtype.kind in {"i", "u"}:
        from .autolabel import BEHAVIOUR_CLASSES

        names = [BEHAVIOUR_CLASSES[int(value)] if 0 <= int(value) < len(BEHAVIOUR_CLASSES) else str(int(value))
                 for value in behaviour]
    else:
        names = [str(value) for value in behaviour]
    return np.array([_BEHAVIOUR_LABEL.get(name, 3) for name in names], dtype=np.int64)
