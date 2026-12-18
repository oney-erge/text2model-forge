"""Apply a deterministic semantic palette before diffusion refines the surface."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import bpy


def _arguments() -> argparse.Namespace:
    raw = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--asset-spec", type=Path)
    parser.add_argument("--source-colors", type=Path,
                        help="the generated geometry (GLB) whose vertex colours came from the approved concept")
    return parser.parse_args(raw)


SOURCE_ATTRIBUTE = "Text2ModelSourceColor"
SOURCE_REACH = 0.02          # of the body's height: farther than this from every coloured vertex, a vertex has no source colour
SOURCE_SHARE = 0.9           # at least this share of a mesh must find one, or the meshes are not the same body


def _source_points(path: Path):
    """World positions and colours (as stored: the file's sRGB bytes read as plain numbers) of the GLB's coloured vertices."""
    import numpy as np

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    imported = [obj for obj in bpy.data.objects if obj not in before]
    points, colours = [], []
    for obj in imported:
        if obj.type != "MESH" or not obj.data.color_attributes:
            continue
        mesh = obj.data
        attribute = mesh.color_attributes.active_color or mesh.color_attributes[0]
        raw = np.empty(len(attribute.data) * 4, dtype=np.float32)
        attribute.data.foreach_get("color", raw)
        raw = raw.reshape(-1, 4)
        if attribute.domain == "CORNER":
            loops = np.empty(len(mesh.loops), dtype=np.int64)
            mesh.loops.foreach_get("vertex_index", loops)
            total = np.zeros((len(mesh.vertices), 4), dtype=np.float64)
            np.add.at(total, loops, raw)
            raw = total / np.maximum(np.bincount(loops, minlength=len(mesh.vertices)), 1)[:, None]
        local = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", local)
        matrix = np.array(obj.matrix_world, dtype=np.float64)
        points.append(local.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3])
        colours.append(np.asarray(raw, dtype=np.float64))
    for obj in imported:
        bpy.data.objects.remove(obj, do_unlink=True)
    if not points:
        return None, None
    return np.concatenate(points), np.concatenate(colours)


def _source_material():
    material = bpy.data.materials.get("Text2Model Source Colour") or bpy.data.materials.new("Text2Model Source Colour")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.inputs["Roughness"].default_value = 0.8
    colour = nodes.new("ShaderNodeVertexColor")
    colour.layer_name = SOURCE_ATTRIBUTE
    links.new(colour.outputs["Color"], principled.inputs["Base Color"])
    links.new(principled.outputs["BSDF"], output.inputs["Surface"])
    return material


def _transfer_source_colors(meshes, path: Path) -> dict[str, object]:
    """Give each body mesh the colour of the nearest vertex of the generated geometry. Image-to-3D writes the approved concept's
    colours onto its mesh; cleanup drops them, and the paint then started from a height-banded guess and words alone (a mage's
    red robe came out purple, 16 December). The meshes share coordinates from D2 to here; one that does not match is left alone."""
    import numpy as np
    from mathutils import kdtree

    points, colours = _source_points(path)
    if points is None:
        return {"status": "no_vertex_colors", "source": str(path)}
    tree = kdtree.KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    height = float(points[:, 2].max() - points[:, 2].min()) or 1.0
    records: dict[str, object] = {}
    for obj in meshes:
        if obj.get("text2model_component_id"):          # generated equipment keeps its semantic material
            continue
        mesh = obj.data
        matrix = obj.matrix_world
        found = np.zeros((len(mesh.vertices), 4), dtype=np.float32)
        near = np.zeros(len(mesh.vertices), dtype=bool)
        for vertex in mesh.vertices:
            _, index, distance = tree.find(matrix @ vertex.co)
            found[vertex.index] = colours[index]
            near[vertex.index] = distance <= SOURCE_REACH * height
        share = float(near.mean()) if len(near) else 0.0
        records[obj.name] = {"vertices": int(len(near)), "with_source_colour": int(near.sum()), "share": round(share, 4)}
        if share < SOURCE_SHARE:
            continue
        existing = mesh.color_attributes.get(SOURCE_ATTRIBUTE)
        if existing is not None:
            mesh.color_attributes.remove(existing)
        attribute = mesh.color_attributes.new(name=SOURCE_ATTRIBUTE, type="BYTE_COLOR", domain="POINT")
        found[:, 3] = np.where(near, 1.0, 0.0)          # alpha marks the vertices that really have a source colour
        attribute.data.foreach_set("color_srgb", found.ravel())
        mesh.materials.clear()
        mesh.materials.append(_source_material())
        for polygon in mesh.polygons:
            polygon.material_index = 0
        obj["text2model_source_colours"] = str(path.name)
    used = [name for name, record in records.items() if record["share"] >= SOURCE_SHARE]
    return {"status": "transferred" if used else "not_the_same_body", "source": str(path), "source_sha256": _sha256(path),
            "meshes": records, "used": used, "reach_of_height": SOURCE_REACH}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _material(
    name: str,
    dark: tuple[float, float, float],
    light: tuple[float, float, float],
    roughness: float,
    metallic: float = 0.0,
):
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.inputs["Roughness"].default_value = roughness
    principled.inputs["Metallic"].default_value = metallic
    coordinates = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 7.0
    noise.inputs["Detail"].default_value = 2.0
    noise.inputs["Roughness"].default_value = 0.62
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.24
    ramp.color_ramp.elements[0].color = (*dark, 1.0)
    ramp.color_ramp.elements[1].position = 0.76
    ramp.color_ramp.elements[1].color = (*light, 1.0)
    links.new(coordinates.outputs["Generated"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], principled.inputs["Base Color"])
    links.new(principled.outputs["BSDF"], output.inputs["Surface"])
    return material


# Whole words: "cloak" must not read as oak. A spec saying only "oak" fell through to the gray fallback, and the paint
# pass, which starts from this base, kept the chair gray.
_WOOD_SPECIES = re.compile(r"\b(?:oak|oaken|pine|walnut|maple|birch|mahogany|teak|cedar|beech|bamboo|planks?)\b")


# Linear-light dark and light ends of the base coat for a requested color.
_REQUESTED = {
    "green": ((0.006, 0.045, 0.012), (0.030, 0.220, 0.060)), "emerald": ((0.004, 0.06, 0.025), (0.02, 0.30, 0.12)),
    "blue": ((0.008, 0.025, 0.090), (0.040, 0.130, 0.400)), "red": ((0.080, 0.008, 0.008), (0.420, 0.040, 0.030)),
    "yellow": ((0.350, 0.220, 0.010), (0.800, 0.550, 0.040)), "gold": ((0.220, 0.130, 0.015), (0.650, 0.420, 0.070)),
    "orange": ((0.250, 0.060, 0.005), (0.750, 0.220, 0.020)), "purple": ((0.050, 0.008, 0.080), (0.220, 0.040, 0.350)),
    "pink": ((0.350, 0.070, 0.120), (0.750, 0.250, 0.380)), "black": ((0.003, 0.003, 0.004), (0.020, 0.020, 0.022)),
    "white": ((0.550, 0.550, 0.520), (0.850, 0.840, 0.800)), "gray": ((0.070, 0.070, 0.075), (0.280, 0.280, 0.290)),
    "grey": ((0.070, 0.070, 0.075), (0.280, 0.280, 0.290)), "silver": ((0.200, 0.210, 0.230), (0.550, 0.570, 0.600)),
    "brown": ((0.065, 0.022, 0.008), (0.300, 0.120, 0.025)), "olive": ((0.030, 0.040, 0.005), (0.150, 0.180, 0.030)),
}


def requested_base(color: str):
    """(dark, light) for "dark green", "light blue", "red"; None for a color not listed."""
    words = color.lower().split()
    if not words or words[-1] not in _REQUESTED:
        return None
    dark, light = _REQUESTED[words[-1]]
    if "dark" in words:
        dark, light = tuple(v * 0.5 for v in dark), tuple(v * 0.5 for v in light)
    elif "light" in words or "pale" in words:
        dark, light = tuple(v + (1 - v) * 0.35 for v in dark), tuple(v + (1 - v) * 0.35 for v in light)
    return dark, light


def _material_descriptor(description: str, index: int, base_color: str = ""):
    value = description.lower()
    if any(token in value for token in ("steel", "iron", "metal", "silver")):
        colors = ((0.025, 0.035, 0.045), (0.20, 0.24, 0.27), 0.46, 0.74)
    elif "stone" in value:
        colors = ((0.08, 0.075, 0.07), (0.34, 0.32, 0.28), 0.91, 0.0)
    elif any(token in value for token in ("wood", "timber")) or _WOOD_SPECIES.search(value):
        colors = ((0.065, 0.022, 0.008), (0.30, 0.12, 0.025), 0.88, 0.0)
    elif "leather" in value:
        colors = ((0.055, 0.025, 0.012), (0.24, 0.105, 0.035), 0.84, 0.0)
    elif re.search(r"\b(?:blue|cobalt)\b", value):
        colors = ((0.018, 0.035, 0.075), (0.055, 0.16, 0.34), 0.91, 0.0)
    # Whole words: "weathered" and "layered" contain "red" and were painted red.
    elif re.search(r"\b(?:red|crimson|reddish)\b", value):
        colors = ((0.075, 0.012, 0.012), (0.34, 0.045, 0.025), 0.9, 0.0)
    elif "skin" in value and any(token in value for token in ("olive", "green", "goblin")):
        colors = ((0.09, 0.16, 0.045), (0.30, 0.43, 0.12), 0.82, 0.0)
    elif "skin" in value:
        colors = ((0.18, 0.075, 0.045), (0.54, 0.28, 0.17), 0.78, 0.0)
    elif any(token in value for token in ("cloth", "fabric", "linen")):
        colors = ((0.025, 0.022, 0.030), (0.105, 0.075, 0.095), 0.92, 0.0)
    else:
        hue = (index * 0.173) % 1.0
        colors = ((0.04 + hue * 0.05, 0.045, 0.055), (0.15 + hue * 0.12, 0.16, 0.18), 0.84, 0.0)
    dark, light, roughness, metallic = colors
    requested = requested_base(base_color) if base_color else None
    if requested:
        dark, light = requested
    key = f"surface_{index:02d}"
    material = _material(
        f"Text2Model {description.title()}", dark, light, roughness, metallic
    )
    return key, material


def _semantic_materials(spec):
    descriptions = [str(item) for item in spec.get("materials", []) if str(item).strip()]
    if not descriptions:
        descriptions = ["neutral worn material"]
    # The requested color of the whole object replaces the first (main) material's color, keeping its finish.
    base_color = str(spec.get("base_color") or "") if spec.get("asset_kind") not in {"character", "creature"} else ""
    return {
        key: {"description": description, "material": material}
        for index, description in enumerate(descriptions)
        for key, material in [_material_descriptor(description, index, base_color if index == 0 else "")]
    }


def _select_index(materials, *tokens: str) -> int:
    records = list(materials.values())
    for index, record in enumerate(records):
        description = record["description"].lower()
        if any(token in description for token in tokens):
            return index
    return 0


def _assign_mesh(obj, materials, *, asset_kind: str) -> dict[str, int]:
    records = list(materials.items())
    obj.data.materials.clear()
    for _, record in records:
        obj.data.materials.append(record["material"])
    counts = {key: 0 for key, _ in records}
    if len(records) == 1:
        for polygon in obj.data.polygons:
            polygon.material_index = 0
            counts[records[0][0]] += 1
        return counts

    name = obj.name.lower()
    if any(token in name for token in ("weapon", "sword", "blade", "club")):
        preferred = _select_index(materials, "steel", "iron", "metal", "wood")
    elif "shield" in name:
        preferred = _select_index(materials, "wood", "steel", "iron", "metal")
    elif asset_kind not in {"character", "creature"}:
        preferred = next(
            (
                index
                for index, (_, record) in enumerate(records)
                if any(token in name for token in record["description"].lower().split())
            ),
            0,
        )
    else:
        preferred = -1

    world_z = [float((obj.matrix_world @ vertex.co).z) for vertex in obj.data.vertices]
    minimum, maximum = min(world_z), max(world_z)
    height = max(maximum - minimum, 1e-6)
    cloth = _select_index(materials, "cloth", "fabric", "linen", "blue", "cobalt")
    leather = _select_index(materials, "leather")
    for polygon in obj.data.polygons:
        normalized_z = (
            sum(world_z[index] for index in polygon.vertices) / len(polygon.vertices) - minimum
        ) / height
        if preferred >= 0:
            index = preferred
        elif normalized_z < 0.20 or 0.43 <= normalized_z <= 0.49:
            index = leather
        elif 0.28 <= normalized_z < 0.57:
            index = cloth
        else:
            index = 0
        polygon.material_index = index
        counts[records[index][0]] += 1
    return counts


def main() -> int:
    args = _arguments()
    source = args.source.resolve()
    output = args.output.resolve()
    report_path = args.report.resolve()
    error_path = report_path.parent / "semantic_surface_error.txt"
    if error_path.is_file():
        error_path.unlink()
    spec = (
        json.loads(args.asset_spec.resolve().read_text(encoding="utf-8"))
        if args.asset_spec is not None
        else {
            "asset_kind": "character",
            "materials": ["olive skin", "charcoal cloth", "worn leather", "dark wood", "iron"],
        }
    )
    materials = _semantic_materials(spec)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and not obj.hide_render]
    if not meshes:
        raise RuntimeError("surface baseline found no visible meshes")
    assignments = {
        obj.name: _assign_mesh(obj, materials, asset_kind=str(spec.get("asset_kind", "character")))
        for obj in meshes
    }
    for obj in meshes:
        obj["text2model_surface_semantics"] = ",".join(materials)
    source_colours = (_transfer_source_colors(meshes, args.source_colors.resolve())
                      if args.source_colors is not None else {"status": "not_requested"})
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    report = {
        "schema_version": 1,
        "stage": "semantic_surface_baseline",
        "source": str(source),
        "source_sha256": _sha256(source),
        "output": str(output),
        "output_sha256": _sha256(output),
        "asset_spec": str(args.asset_spec.resolve()) if args.asset_spec is not None else None,
        "asset_spec_sha256": _sha256(args.asset_spec.resolve()) if args.asset_spec is not None else None,
        "asset_kind": spec.get("asset_kind", "character"),
        "meshes": [obj.name for obj in meshes],
        "material_face_counts": assignments,
        "palette": {key: record["description"] for key, record in materials.items()},
        "source_colours": source_colours,
        "source_colours_sha256": source_colours.get("source_sha256"),
        "automatic_gate_passed": all(sum(values.values()) > 0 for values in assignments.values()),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback

        raw = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
        if "--report" in raw:
            report = Path(raw[raw.index("--report") + 1]).resolve()
            (report.parent / "semantic_surface_error.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
        raise
