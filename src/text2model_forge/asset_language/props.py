"""Replace a separately bound rigid prop without rebuilding the character or its clips."""

from __future__ import annotations

import copy
import hashlib

import numpy as np

from .program import Patch, Program, apply
from .timing import _pack_glb, _unpack_glb


def rigid_node(document, part_id, socket):
    nodes = document["nodes"]
    matches = [i for i, node in enumerate(nodes) if node.get("name") == part_id]
    if len(matches) != 1:
        raise ValueError("expected a unique separately mounted prop node")
    i = matches[0]
    node = nodes[i]
    parents = [n for n in nodes if i in n.get("children", [])]
    if (len(parents) != 1 or parents[0].get("name") != socket or "mesh" not in node
            or "skin" in node or node.get("children") or "matrix" in node or node.get("extensions")):
        raise ValueError("prop is not a separately mounted rigid mesh")
    if any(c["target"].get("node") == i for animation in document.get("animations", []) for c in animation["channels"]):
        raise ValueError("prop has its own animated transform")
    scale = node.get("scale", [1, 1, 1])
    if not np.allclose(scale, scale[0]) or not np.isfinite(scale).all() or scale[0] <= 0:
        raise ValueError("prop scale must be positive and uniform")
    return i, node


def construct_socket_donor(program: Program, source: bytes, part_id: str):
    """Build a supported rigid shape in the existing measured prop's grip frame."""
    from .rig_import import _world_matrices
    from .rigid_shapes import PROP_HEIGHT_FRACTIONS, make_prop
    from .texture_regions import _array

    part = next((p for p in program.parts if p.id == part_id), None)
    if part is None or part.kind != "rigid_held" or part.shape not in PROP_HEIGHT_FRACTIONS:
        raise ValueError("requested shape has no rigid held-prop constructor")
    doc, blob = _unpack_glb(source)
    nodes = doc["nodes"]
    _, old = rigid_node(doc, part_id, part.socket)
    _, world = _world_matrices(nodes)
    heights = []
    for i, node in enumerate(nodes):
        if "skin" not in node or "mesh" not in node:
            continue
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            points = _array(doc, blob, primitive["attributes"]["POSITION"], 3)
            heights.append(points @ world[i, 1, :3] + world[i, 1, 3])
    if not heights:
        raise ValueError("prop sizing requires the measured body surface")
    height = float(np.ptp(np.concatenate(heights)))
    length = height * PROP_HEIGHT_FRACTIONS[part.shape]
    static = make_prop(part.shape, length)
    donor, binary = _unpack_glb(static)
    mesh = next(n["mesh"] for n in donor["nodes"] if "mesh" in n)
    donor["nodes"] = [
        {"name": part_id, "mesh": mesh, "translation": old.get("translation", [0., 0., 0.]),
         "rotation": old.get("rotation", [0., 0., 0., 1.]), "scale": [1., 1., 1.],
         "extras": {"shape": part.shape, "source_sha256": hashlib.sha256(static).hexdigest()}},
        {"name": part.socket, "children": [0]},
    ]
    donor["scenes"] = [{"nodes": [1]}]
    donor["scene"] = 0
    donor["asset"].setdefault("extras", {})["revision"] = program.revision
    return _pack_glb(donor, binary)


def replace_prop(program: Program, patch: Patch, source: bytes, donor: bytes, donor_program: Program, part_id: str):
    child = apply(program, patch)
    patch.require_reusable_motion(program)
    old_parts = {part.id: part for part in program.parts}
    new_parts = {part.id: part for part in child.parts}
    offered = {part.id: part for part in donor_program.parts}
    if part_id not in old_parts or part_id not in new_parts or part_id not in offered:
        raise ValueError("prop must have a stable part ID")
    old, new = old_parts[part_id], new_parts[part_id]
    if old.kind not in ("rigid_held", "rigid_mounted") or new.shape == old.shape:
        raise ValueError("expected a rigid prop replacement")
    if new.model_copy(update={"shape": old.shape, "paint": old.paint}) != old or offered[part_id] != new:
        raise ValueError("donor must match the requested part, behavior and socket")
    if (child.phases != program.phases or old_parts.keys() != new_parts.keys()
            or any(old_parts[name] != p for name, p in new_parts.items() if name != part_id)):
        raise ValueError("a rigid replacement cannot change the body or motion")

    doc, original = _unpack_glb(source)
    replacement, donor_blob = _unpack_glb(donor)
    if replacement["asset"].get("extras", {}).get("revision") != donor_program.revision:
        raise ValueError("donor does not carry the offered program revision")

    index, original_node = rigid_node(doc, part_id, old.socket)
    _, donor_node = rigid_node(replacement, part_id, old.socket)
    for name, default in (("translation", [0, 0, 0]), ("rotation", [0, 0, 0, 1])):
        if not np.allclose(original_node.get(name, default), donor_node.get(name, default), atol=1e-6):
            raise ValueError("donor and target grip frames differ")
    if donor_node.get("extras", {}).get("shape") not in (None, new.shape):
        raise ValueError("donor node has a different shape")
    updated = copy.deepcopy(doc)
    blob = bytearray(original)
    mesh_index = _copy_mesh(updated, blob, replacement, donor_blob, donor_node["mesh"])
    node = updated["nodes"][index]
    node["mesh"] = mesh_index
    node["scale"] = donor_node.get("scale", [1, 1, 1])
    grip_fit = None
    if (old.kind == "rigid_held" and old.socket in {"hand_r", "hand_l"}
            and any(n.get("name") == "Forge basis" for n in doc["nodes"])):
        from .hand_fit import fit_grip

        # A staff and a sword cannot safely inherit the same carrying angle.
        node["translation"], node["rotation"], grip_fit = fit_grip(child, source, new, donor=donor)
    node.setdefault("extras", {}).update(donor_node.get("extras", {}))
    node["extras"]["part_id"] = part_id
    updated["asset"].setdefault("extras", {})["revision"] = child.revision
    blob.extend(b"\0" * (-len(blob) % 4))
    updated["buffers"][0]["byteLength"] = len(blob)
    result = _pack_glb(updated, blob)
    reread, binary = _unpack_glb(result)
    if not binary.startswith(original):
        raise ValueError("replacement changed original surface or animation data")
    restored = copy.deepcopy(reread)
    restored["asset"] = doc["asset"]
    restored["nodes"][index] = original_node
    restored["buffers"] = doc["buffers"]
    _restore_resources(restored, doc)
    if restored != doc:
        raise ValueError("replacement changed unrelated data")
    digest = lambda data: hashlib.sha256(data).hexdigest()
    return result, {"revision": child.revision, "part": part_id, "socket": old.socket,
                    "source_sha256": digest(source), "donor_sha256": digest(donor), "sha256": digest(result),
                    "original_binary_preserved": True, "original_animation_preserved": True,
                    "grip_fit": grip_fit,
                    "new_mesh": node["mesh"], "status": "unreviewed rigid replacement"}


def _copy_mesh(updated, blob, replacement, donor_blob, mesh_index):
    mapped = {}

    def append(section, old_index):
        token = (section, old_index)
        if token in mapped:
            return mapped[token]
        item = copy.deepcopy(replacement[section][old_index])
        if item.get("extensions"):
            raise ValueError("extended donor resources require a dedicated importer")
        if section == "bufferViews":
            start = item.get("byteOffset", 0)
            end = start + item["byteLength"]
            if item.get("buffer", 0) != 0 or not 0 <= start < end <= len(donor_blob):
                raise ValueError("invalid donor buffer view")
            blob.extend(b"\0" * (-len(blob) % 4))
            item["byteOffset"] = len(blob)
            blob.extend(donor_blob[start:end])
        elif section == "accessors":
            if "sparse" in item or "bufferView" not in item:
                raise ValueError("expected a dense donor mesh accessor")
            item["bufferView"] = append("bufferViews", item["bufferView"])
        elif section == "images":
            if "uri" in item or "bufferView" not in item:
                raise ValueError("donor textures must be embedded")
            item["bufferView"] = append("bufferViews", item["bufferView"])
        elif section == "textures":
            item["source"] = append("images", item["source"])
            if "sampler" in item:
                item["sampler"] = append("samplers", item["sampler"])
        elif section == "materials":
            for group in (item, item.get("pbrMetallicRoughness", {})):
                for name, value in group.items():
                    if name.endswith("Texture") and isinstance(value, dict):
                        if value.get("extensions"):
                            raise ValueError("extended texture coordinates are unsupported")
                        value["index"] = append("textures", value["index"])
        elif section == "meshes":
            for primitive in item["primitives"]:
                if (primitive.get("extensions") or primitive.get("targets") or any(
                        key.startswith(("JOINTS_", "WEIGHTS_")) for key in primitive["attributes"])):
                    raise ValueError("donor must be rigid, uncompressed geometry")
                primitive["attributes"] = {k: append("accessors", v) for k, v in primitive["attributes"].items()}
                if "indices" in primitive:
                    primitive["indices"] = append("accessors", primitive["indices"])
                if "material" in primitive:
                    primitive["material"] = append("materials", primitive["material"])
        values = updated.setdefault(section, [])
        mapped[token] = len(values)
        values.append(item)
        return mapped[token]

    return append("meshes", mesh_index)


def _restore_resources(restored, doc):
    for section in ("meshes", "materials", "textures", "images", "samplers", "accessors", "bufferViews"):
        if section in doc:
            restored[section] = restored[section][:len(doc[section])]
        else:
            restored.pop(section, None)


def upright_grip(program, rig, clip, part_id, phase_id):
    """Find the constant local shaft direction most aligned with world up during a phase."""
    from ..articulation.motion import clip_world, matrix_to_quat
    from ..articulation.retarget import _rotation_between

    part = next(p for p in program.parts if p.id == part_id)
    phases, duration = program.motion_phases()
    phase = next(p for p in phases if p.name == phase_id)
    if part.socket not in clip.joint_ids or abs((clip.frames-1)/clip.fps-duration) > 1e-5:
        raise ValueError("grip optimization needs matching socket motion and phase clock")
    index = [j.joint_id for j in rig.joints].index(part.socket)
    times = np.arange(clip.frames)/clip.fps
    window = (times >= phase.start_fraction*duration - 1e-6) & (times <= phase.end_fraction*duration + 1e-6)
    rotations = clip_world(rig,clip)[window,index,:3,:3]
    axis = rotations[:,2,:].mean(axis=0)
    if np.linalg.norm(axis) < .2:
        raise ValueError("no stable upright grip direction during the phase")
    axis /= np.linalg.norm(axis)
    quaternion = matrix_to_quat(_rotation_between(np.array([0.,1.,0.]),axis))
    angles = np.degrees(np.arccos(np.clip(rotations[:,2,:] @ axis,-1.,1.)))
    return quaternion, {"phase":phase_id,"mean_angle_from_up_deg":float(angles.mean()),"max_angle_from_up_deg":float(angles.max())}


def attach_prop(program, source, donor, part_id, *, offset=(0., 0., 0.), scale=1.0, rotation=None):
    """Attach a static Y-up donor to a named aligned solver joint at a supplied grip offset."""
    part = next((p for p in program.parts if p.id == part_id), None)
    if part is None or part.kind not in {"rigid_held", "rigid_mounted"}:
        raise ValueError("program needs an explicit rigid part and socket")
    doc, original = _unpack_glb(source)
    replacement, donor_blob = _unpack_glb(donor)
    meshes = [n for n in replacement["nodes"] if "mesh" in n]
    if (replacement.get("skins") or replacement.get("animations") or len(meshes) != 1
            or any(k in meshes[0] for k in ("matrix", "translation", "rotation", "scale"))):
        raise ValueError("donor needs one normalized static mesh at its grip origin")
    nodes = doc["nodes"]
    if any(n.get("name") == part_id for n in nodes):
        raise ValueError("this part already has a node")
    sockets = {i for skin in doc.get("skins", []) for i in skin["joints"] if nodes[i].get("name") == part.socket}
    rotation = np.asarray([2**-.5,0.,0.,2**-.5] if rotation is None else rotation, dtype=float)
    if (len(sockets) != 1 or np.shape(offset) != (3,) or not np.isfinite(offset).all() or not np.isfinite(scale) or scale <= 0
            or rotation.shape != (4,) or not np.isfinite(rotation).all() or not np.isclose(np.linalg.norm(rotation),1.,atol=1e-5)):
        raise ValueError("expected one existing socket and a finite grip transform")
    socket = sockets.pop()
    updated = copy.deepcopy(doc)
    blob = bytearray(original)
    mesh_index = _copy_mesh(updated, blob, replacement, donor_blob, meshes[0]["mesh"])
    index = len(nodes)
    updated["nodes"][socket].setdefault("children", []).append(index)
    updated["nodes"].append({"name": part.id, "mesh": mesh_index, "translation": list(offset),
                             "rotation": rotation.tolist(), "scale": [scale]*3,
                             "extras": {"part_id": part.id, "shape": part.shape, "source_sha256": hashlib.sha256(donor).hexdigest()}})
    updated["asset"].setdefault("extras", {})["revision"] = program.revision
    updated["buffers"][0]["byteLength"] = len(blob)
    result = _pack_glb(updated, blob)
    restored, binary = _unpack_glb(result)
    restored["asset"] = doc["asset"]
    restored["nodes"].pop()
    restored["nodes"][socket] = doc["nodes"][socket]
    restored["buffers"] = doc["buffers"]
    _restore_resources(restored, doc)
    if restored != doc or not binary.startswith(original):
        raise ValueError("attachment changed the original skin, materials or animation")
    return result, {"revision": program.revision, "part": part.id, "socket": part.socket,
                    "source_sha256": hashlib.sha256(source).hexdigest(), "sha256": hashlib.sha256(result).hexdigest(),
                    "offset_m": list(offset), "rotation_xyzw":rotation.tolist(), "scale": scale, "status": "unreviewed rigid attachment"}
