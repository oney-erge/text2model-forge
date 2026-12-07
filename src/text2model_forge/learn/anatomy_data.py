"""Training records for T1, the anatomy model (plan §4 T1): points in, parts, behaviour, skeleton, weights out.

Sources:

* Articulation-XL2.0 (rigged, not animated): per-asset mesh, normals, 8192 surface samples with
  normals, joints with names and bones, sparse skin weights. Behaviour labels use the static rule:
  a mesh component weighted (almost) entirely to one bone is rigid, held when that bone is a hand;
  everything else is skin. Animated sources (``autolabel.label_asset``) give the full behaviour set.
* Any rigged asset Forge exports itself (``articulation_blend_export.py``).

One record per asset (``.npz``): ``points`` (P,3) normalised to a unit-height box, ``normals``,
``part`` (P,), ``behaviour`` (P,), ``joints`` (J,3), ``parents`` (J,), ``joint_vocab`` (J,) vocabulary
index (0 = unnamed), ``weight_index``/``weight_value`` (P,4), plus licence and source fields.
"""
from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from ..articulation.skeletons import normalize_bone_name, vocabulary
from .autolabel import BEHAVIOUR_CLASSES, components

VOCABULARY = ["<unnamed>"] + sorted(vocabulary())
VOCAB_INDEX = {name: i for i, name in enumerate(VOCABULARY)}


def joint_vocab_index(name: str) -> int:
    semantic = normalize_bone_name(name)
    return VOCAB_INDEX.get(semantic, 0) if semantic else 0


def _parents(joint_count: int, bones: np.ndarray, root: int) -> np.ndarray:
    parents = -np.ones(joint_count, dtype=np.int64)
    for parent, child in np.asarray(bones, dtype=np.int64).reshape(-1, 2):
        parents[child] = parent
    parents[root] = -1
    return parents


def static_behaviour(faces: np.ndarray, weights_dense: np.ndarray, vocab: np.ndarray, *, share: float = 0.98,
                     min_vertices: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex part ids and behaviour from weights alone (no animation available)."""
    part = components(faces, len(weights_dense))
    behaviour = np.zeros(len(weights_dense), dtype=np.int64)
    hand_names = {i for name, i in VOCAB_INDEX.items() if name.startswith(("hand", "thumb", "index", "middle", "ring", "pinky"))}
    for p in np.unique(part):
        members = np.flatnonzero(part == p)
        if len(members) < min_vertices:
            continue
        totals = weights_dense[members].sum(axis=0)
        dominant = int(np.argmax(totals))
        if totals[dominant] / max(totals.sum(), 1e-12) >= share and np.all(weights_dense[members, dominant] >= share):
            held = int(vocab[dominant]) in hand_names
            behaviour[members] = BEHAVIOUR_CLASSES.index("rigid_held" if held else "rigid_mounted")
    return part, behaviour


def _nearest_vertices(points: np.ndarray, vertices: np.ndarray, chunk: int = 1024) -> np.ndarray:
    result = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        result[start:start + chunk] = np.argmin(((block[:, None, :] - vertices[None, :, :]) ** 2).sum(axis=2), axis=1)
    return result


def joints_inside(points: np.ndarray, joints: np.ndarray, *, radius: float = 0.15, min_directions: int = 5) -> np.ndarray:
    """Per joint: is it inside the body the surface points describe? (``data-curation-plan.md`` 10.3)

    A joint is inside when surface points surround it: within ``radius`` (record units, about body
    heights) there is a point in at least ``min_directions`` of the six axis directions, each direction a
    45° cone. The 1 December warrior rig failed this way: its joints sat in front of the body because the
    sword and cape had widened its bounding box.
    """
    points = np.asarray(points, dtype=np.float64)
    result = np.zeros(len(joints), dtype=bool)
    directions = np.vstack([np.eye(3), -np.eye(3)])
    for index, joint in enumerate(np.asarray(joints, dtype=np.float64)):
        offsets = points - joint
        distance = np.linalg.norm(offsets, axis=1)
        near = offsets[(distance <= radius) & (distance > 1e-9)]
        if not len(near):
            continue
        cosines = (near @ directions.T) / np.linalg.norm(near, axis=1, keepdims=True)
        result[index] = int((cosines >= math.cos(math.pi / 4)).any(axis=0).sum()) >= min_directions
    return result


def joints_inside_fraction(points: np.ndarray, joints: np.ndarray, **kwargs) -> float:
    """Share of joints inside the body; plan 10.3 rejects a record under 0.9 (``joints_outside``)."""
    inside = joints_inside(points, joints, **kwargs)
    return float(inside.mean()) if len(inside) else 0.0


def convert_record(item: dict, *, max_vertices: int = 60000) -> dict | None:
    vertices = np.asarray(item["vertices"], dtype=np.float64)
    faces = np.asarray(item["faces"], dtype=np.int64)
    joints = np.asarray(item["joints"], dtype=np.float64)
    if len(vertices) > max_vertices or len(joints) < 2 or len(joints) > 128:
        return None
    shape = tuple(item["skinning_weights_shape"])
    dense = np.zeros(shape, dtype=np.float64)
    dense[np.asarray(item["skinning_weights_row"]), np.asarray(item["skinning_weights_col"])] = np.asarray(item["skinning_weights_value"])
    if dense.shape[0] != len(vertices):
        return None
    totals = dense.sum(axis=1, keepdims=True)
    dense = np.where(totals > 0, dense / np.where(totals > 0, totals, 1), 0.0)
    names = [str(n) for n in item.get("joint_names", [f"joint_{i}" for i in range(len(joints))])]
    vocab = np.array([joint_vocab_index(n) for n in names], dtype=np.int64)
    part, behaviour = static_behaviour(faces, dense, vocab)
    cloud = np.asarray(item["pc_w_norm"], dtype=np.float32)
    points, normals = cloud[:, :3].astype(np.float64), cloud[:, 3:6].astype(np.float32)
    nearest = _nearest_vertices(points, vertices)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    centre, scale = (low + high) / 2, float((high - low).max()) or 1.0
    order = np.argsort(-dense[nearest], axis=1)[:, :4]
    values = np.take_along_axis(dense[nearest], order, axis=1)
    values /= np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
    return {"points": ((points - centre) / scale).astype(np.float32), "normals": normals,
            "part": part[nearest].astype(np.int32), "behaviour": behaviour[nearest].astype(np.int8),
            "joints": ((joints - centre) / scale).astype(np.float32),
            "parents": _parents(len(joints), item["bones"], int(item.get("root_index", 0))).astype(np.int16),
            "joint_vocab": vocab.astype(np.int16), "weight_index": order.astype(np.int16), "weight_value": values.astype(np.float32),
            "uuid": np.array(str(item.get("uuid", ""))), "source": np.array("articulation-xl2"),
            "licence": np.array("research (CC-BY-4.0 annotations; Objaverse-XL per-object mesh terms)")}


def is_mixamo_rig(item: dict) -> bool:
    """An item whose joints carry Mixamo auto-rig names (``mixamorig*``), whatever its file path says.

    Such items are always excluded (data-curation-plan rule 1.1); the file path alone does not show them.
    """
    return any("mixamo" in str(name).lower() for name in item.get("joint_names", []))


def convert_articulation_xl(npz_path: Path, out: Path, *, limit: int | None = None, log=print) -> dict:
    """Split an Articulation-XL2.0 NPZ into per-asset T1 records (pickles read data-only)."""
    from .records import DataOnlyUnpickler, _read_header

    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(npz_path) as archive, archive.open("arr_0.npy") as handle:
        version = np.lib.format.read_magic(handle)
        _read_header(handle, version)
        records = DataOnlyUnpickler(io.BufferedReader(handle)).load()
    kept, skipped, mixamo = [], 0, 0
    for index, item in enumerate(records):
        if limit is not None and len(kept) >= limit:
            break
        if is_mixamo_rig(item):
            mixamo += 1
            continue
        converted = convert_record(item)
        if converted is None:
            skipped += 1
            continue
        name = f"axl_{index:05d}.npz"
        np.savez_compressed(out / name, **converted)
        kept.append({"file": name, "joints": int(len(converted["joints"])), "uuid": str(converted["uuid"]),
                     "named_joints": int((converted["joint_vocab"] > 0).sum()),
                     "rigid_points": int((converted["behaviour"] > 0).sum())})
        if len(kept) % 200 == 0:
            log(f"converted {len(kept)} assets")
    index = {"records": kept, "skipped": skipped, "skipped_mixamo_rigs": mixamo, "vocabulary": VOCABULARY,
             "behaviours": list(BEHAVIOUR_CLASSES), "source": str(npz_path), "licence": "research"}
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return {"kept": len(kept), "skipped": skipped, "skipped_mixamo_rigs": mixamo}
