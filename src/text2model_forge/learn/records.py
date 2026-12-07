"""Readers for training data, converted to the articulation kernel's own types.

* UniML3D (UniMate's dataset): canonical clips (Y up, +Z forward) and per-skeleton conditioning.
  Converted to Forge's frame (Z up, -Y forward) as an ``ArticulationSpec`` on a world-aligned
  T-pose bind plus ``MotionClip`` deltas, so F3, physics and the director run on them unchanged.
* Downloaded pickles (``cond.npy``) are read with a restricted unpickler that admits only numpy
  arrays and plain containers: a downloaded pickle is code, and this one should be only data.
"""
from __future__ import annotations

import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

from ..articulation.contracts import ArticulationSpec, Joint
from ..articulation.motion import MotionClip, matrix_to_quat, quat_to_matrix
from ..articulation.skeletons import normalize_bone_name

# Canonical (x, y up, z forward) -> Forge (x, z up, -y forward): a proper rotation.
CANONICAL_TO_FORGE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

_ALLOWED = {
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"), ("builtins", "frozenset"),
    ("builtins", "int"), ("builtins", "float"), ("builtins", "str"), ("builtins", "bytes"), ("builtins", "bool"),
    ("collections", "OrderedDict"), ("numpy", "float64"), ("numpy", "float32"), ("numpy", "int64"), ("numpy", "int32"),
}


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED or module in {"numpy.dtypes"}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name} from a data file")


def _read_header(handle, version):
    """Public numpy header readers (the private ``_read_array_header`` is gone in newer numpy)."""
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(handle)
    return np.lib.format.read_array_header_2_0(handle)


def load_pickled_npy(path: Path | str):
    """``np.load(..., allow_pickle=True).item()`` for object arrays, admitting only data classes."""
    with open(path, "rb") as handle:
        version = np.lib.format.read_magic(handle)
        shape, fortran, dtype = _read_header(handle, version)
        if dtype.hasobject:
            value = DataOnlyUnpickler(handle).load()
        else:
            value = np.fromfile(handle, dtype=dtype).reshape(shape, order="F" if fortran else "C")
    if isinstance(value, np.ndarray) and value.dtype == object and value.shape == ():
        return value.item()
    return value


def load_npz_safely(path: Path | str) -> dict:
    """Read an NPZ, unpickling object arrays only through the data-only unpickler."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as member:
                buffer = io.BytesIO(member.read())
            version = np.lib.format.read_magic(buffer)
            shape, fortran, dtype = _read_header(buffer, version)
            if dtype.hasobject:
                value = DataOnlyUnpickler(buffer).load()
            else:
                value = np.frombuffer(buffer.read(), dtype=dtype).reshape(shape, order="F" if fortran else "C")
            result[name[:-4] if name.endswith(".npy") else name] = value
    return result


def _wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 1:], q[..., :1]], axis=-1)


def _global_rotations(local: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """(..., J, 3, 3) global rotation matrices from local ones, parents before children."""
    result = np.empty_like(local)
    for j, parent in enumerate(parents):
        result[..., j, :, :] = local[..., j, :, :] if parent < 0 else result[..., parent, :, :] @ local[..., j, :, :]
    return result


def _order(parents: np.ndarray) -> list[int]:
    placed, order = set(), []
    while len(order) < len(parents):
        for j, p in enumerate(parents):
            if j not in placed and (p < 0 or p in placed):
                order.append(j)
                placed.add(j)
    return order


def uniml3d_spec(cond: dict, object_type: str, *, family: str = "other") -> ArticulationSpec:
    """ArticulationSpec on the canonical T-pose, world-aligned bind, Forge axes."""
    parents = np.asarray(cond["parents"], dtype=np.int64)
    rest = np.asarray(cond["tpos_first_frame"], dtype=np.float64) @ CANONICAL_TO_FORGE.T
    clean = [str(n) for n in cond.get("clean_joint_names", cond["joint_names"])]
    raw = [str(n) for n in cond["joint_names"]]
    joints = []
    ids = [f"{j:03d}_{clean[j]}".replace(" ", "_")[:60] for j in range(len(parents))]
    for j in _order(parents):
        parent = int(parents[j])
        translation = rest[j] - (rest[parent] if parent >= 0 else 0.0)
        semantic = normalize_bone_name(clean[j]) or normalize_bone_name(raw[j])
        joints.append(Joint(joint_id=ids[j], parent_id=ids[parent] if parent >= 0 else None, kind="ball",
                            translation=tuple(float(x) for x in translation), rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                            semantic=semantic, description=f"{clean[j]} ({raw[j]})"[:200], confidence=0.9))
    digest = __import__("hashlib").sha256(json.dumps([object_type, ids]).encode()).hexdigest()
    return ArticulationSpec(source_sha256=digest, family=family, coordinate_system="right-handed z-up, front -y (from UniML3D canonical)",
                            joints=joints)


def uniml3d_clip(cond: dict, clip: dict, spec: ArticulationSpec, *, name: str, licence: str = "research") -> MotionClip:
    """Convert a UniML3D training clip to deltas on ``uniml3d_spec``'s world-aligned bind."""
    parents = np.asarray(cond["parents"], dtype=np.int64)
    local = quat_to_matrix(_wxyz_to_xyzw(np.asarray(clip["local_rotations"], dtype=np.float64)))
    rest_global = quat_to_matrix(_wxyz_to_xyzw(np.asarray(cond["tpos_global_rotations"], dtype=np.float64)))
    world = _global_rotations(local, parents)                                  # (F, J, 3, 3)
    delta_world = world @ np.swapaxes(rest_global, -1, -2)[None]                # rest -> posed
    m = CANONICAL_TO_FORGE
    delta_world = m @ delta_world @ m.T
    deltas = np.empty_like(delta_world)
    for j, parent in enumerate(parents):
        deltas[:, j] = delta_world[:, j] if parent < 0 else np.swapaxes(delta_world[:, parent], -1, -2) @ delta_world[:, j]
    positions = np.asarray(clip["global_positions"], dtype=np.float64) @ m.T
    rest = np.asarray(cond["tpos_first_frame"], dtype=np.float64) @ m.T
    root = int(np.flatnonzero(parents < 0)[0])
    ids = [j.joint_id for j in sorted(spec.joints, key=lambda j: int(j.joint_id[:3]))]
    fps = float(np.asarray(clip.get("fps", 30)))
    return MotionClip(fps=fps, joint_ids=ids, rotations=matrix_to_quat(deltas), root_translation=positions[:, root] - rest[root],
                      name=name, source="uniml3d", licence=licence)


EXCLUDED_UNIML3D_SUBSETS = frozenset({"mixamo", "truebones"})


def iter_uniml3d(root: Path | str, datasets: tuple[str, ...] = ("objaverse",), *, limit: int | None = None):
    """Yield (object_type, cond, clip name, clip arrays, caption) from a downloaded ``features/`` tree.

    Only the ``objaverse`` subset may be read; the excluded subsets are refused (data-curation-plan rule 1.1).
    """
    refused = sorted(set(datasets) & EXCLUDED_UNIML3D_SUBSETS)
    if refused:
        raise ValueError(f"UniML3D subsets {refused} are excluded and may not be read")
    root = Path(root)
    count = 0
    for dataset in datasets:
        base = root / "features" / dataset
        if not (base / "cond.npy").exists():
            continue
        conds = load_pickled_npy(base / "cond.npy")
        captions = json.loads((base / "captions.json").read_text(encoding="utf-8")) if (base / "captions.json").exists() else {}
        for path in sorted((base / "motions").glob("*.npz")):
            stem = path.stem
            object_type = next(iter(conds)) if len(conds) == 1 else next((o for o in conds if stem.startswith(f"{o}-")), None)
            if object_type is None:
                continue
            data = load_npz_safely(path)
            yield dataset, object_type, conds[object_type], stem, data, captions.get(stem) or conds[object_type].get("captions", {}).get(stem)
            count += 1
            if limit is not None and count >= limit:
                return
