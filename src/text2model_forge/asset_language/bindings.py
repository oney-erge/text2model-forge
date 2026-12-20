"""Discover editable regions and motion intervals from identifiable delivered data."""

from __future__ import annotations

import hashlib

from .runtime import Interval, Region, Selection
from .timing import _pack_glb, _read, _unpack_glb


def verify_weapon_motion(program, doc):
    """A matching phase clock alone cannot identify a particular weapon trajectory."""
    from .props import rigid_node

    motion = program.motion
    if motion is None:
        return
    animations = [a for a in doc.get("animations", []) if a.get("name") == program.asset]
    if len(animations) != 1:
        raise ValueError("weapon motion requires a unique authored animation")
    extras = animations[0].get("extras", {})
    if (extras.get("program_revision") != program.revision
            or extras.get("weapon_motion") != motion.model_dump(mode="json")
            or extras.get("motion_phases") != [p.model_dump(mode="json") for p in program.motion_phases()[0]]):
        raise ValueError("weapon motion does not match the clip, rebuild with program build-reference")
    part = next(p for p in program.parts if p.id == motion.part)
    index, node = rigid_node(doc, part.id, part.socket)
    joints = {j for skin in doc.get("skins", []) for j in skin["joints"]}
    sockets = {j for j in joints if index in doc["nodes"][j].get("children", [])}
    if node.get("extras", {}).get("shape") != part.shape or not any(
        c["target"]["node"] in sockets and c["target"]["path"] == "rotation"
        for c in animations[0]["channels"]
    ):
        raise ValueError("weapon motion requires the scored shape on an animated hand joint")


def discover(program, data):
    """Trust exact part IDs and authored phase receipts; report unresolved intent."""
    doc, _ = _unpack_glb(data)
    source = {
        "revision": program.revision,
        "source_sha256": hashlib.sha256(data).hexdigest(),
    }
    bindings = []
    parts = {p.id: p for p in program.parts}
    blocked_parts = set()
    for mesh_id, mesh in enumerate(doc.get("meshes", [])):
        uses = [node for node in doc["nodes"] if node.get("mesh") == mesh_id]
        for i, primitive in enumerate(mesh["primitives"]):
            part_id = (
                primitive.get("extras", {}).get("part_id")
                or mesh.get("extras", {}).get("part_id")
                or (
                    uses[0].get("extras", {}).get("part_id") if len(uses) == 1 else None
                )
            )
            if part_id not in parts:
                continue
            material = (
                doc.get("materials", [])[primitive["material"]]
                if "material" in primitive
                else {}
            )
            if (
                len(uses) != 1
                or parts[part_id].protect
                or primitive.get("extensions")
                or any(key.startswith("COLOR_") for key in primitive["attributes"])
            ):
                blocked_parts.add(part_id)
                continue
            if any(
                key.endswith("Texture")
                for group in (material, material.get("pbrMetallicRoughness", {}))
                for key in group
            ):
                from .texture_regions import inspect

                try:
                    image, _ = inspect(data, mesh_id, i)
                except (ValueError, KeyError, TypeError, IndexError):
                    blocked_parts.add(part_id)
                    continue
                bindings.append(
                    Region(
                        kind="texture",
                        part=part_id,
                        mesh=mesh_id,
                        primitive=i,
                        image_sha256=image,
                        **source,
                    )
                )
                continue
            bindings.append(
                Selection(
                    kind="material", part=part_id, mesh=mesh_id, primitive=i, **source
                )
            )
    bindings = [b for b in bindings if b.part not in blocked_parts]
    matched = set()
    expected, duration = program.motion_phases() if program.phases else ([], 0.0)
    joints = {j for skin in doc.get("skins", []) for j in skin["joints"]}
    descendants = {
        c for i in joints for c in doc["nodes"][i].get("children", []) if c in joints
    }
    root_nodes = joints - descendants
    for animation in doc.get("animations", []):
        name = animation.get("name")
        extras = animation.get("extras", {})
        if not name or not expected:
            continue
        if program.motion is not None and (
            name != program.asset or extras.get("weapon_motion") != program.motion.model_dump(mode="json")
        ):
            continue
        # Proprietary or malformed tracks remain unresolved, independently of other clips.
        try:
            clip = _read(data, name)
        except ValueError:
            continue
        if extras.get("program_revision") == program.revision and extras.get(
            "motion_phases"
        ) == [p.model_dump(mode="json") for p in expected]:
            span = float(clip.grid[-1] - clip.grid[0])
            if abs(span - duration) > 1e-5:
                continue
            intervals = [
                (
                    p.name,
                    float(clip.grid[0] + p.start_fraction * duration),
                    float(clip.grid[0] + p.end_fraction * duration),
                )
                for p in expected
            ]
        else:
            if program.motion is not None:
                continue
            # An independently named standalone clip can be matched to a unique
            # explicitly named phase with the same clock. Its action remains unreviewed.
            phases = [p for p in program.phases if p.id == name and p.action == name]
            if (
                len(phases) != 1
                or abs(
                    float(clip.grid[-1] - clip.grid[0])
                    - phases[0].seconds / phases[0].rate
                )
                > 1e-5
            ):
                continue
            intervals = [(phases[0].id, float(clip.grid[0]), float(clip.grid[-1]))]
        for phase, start, end in intervals:
            if phase in matched:
                raise ValueError(f"ambiguous motion binding for {phase}")
            try:
                clip.segment(start, end)
            except ValueError:
                continue
            matched.add(phase)
            root_node = next(iter(root_nodes)) if len(root_nodes) == 1 else None
            joint = (
                doc["nodes"][root_node].get("name")
                if root_node is not None and (root_node, "translation") in clip.tracks
                else None
            )
            bindings.append(
                Interval(
                    kind="interval",
                    phase=phase,
                    clip=name,
                    start_s=start,
                    end_s=end,
                    joint=joint,
                    **source,
                )
            )
    return bindings, {
        "unbound_material_parts": sorted(
            set(parts)
            - {b.part for b in bindings if isinstance(b, (Selection, Region))}
        ),
        "unbound_phases": [p.id for p in program.phases if p.id not in matched],
    }


def refresh(bindings, revision, data, *, changed_interval=None):
    digest = hashlib.sha256(data).hexdigest()
    refreshed = []
    for binding in bindings:
        values = {"revision": revision, "source_sha256": digest}
        if changed_interval and isinstance(binding, Interval):
            old, new = changed_interval
            if binding.phase == old.phase:
                values.update(start_s=new.start_s, end_s=new.end_s)
            elif binding.clip == old.clip and binding.start_s >= old.end_s - 1e-6:
                shift = new.end_s - old.end_s
                values.update(
                    start_s=binding.start_s + shift, end_s=binding.end_s + shift
                )
        if isinstance(binding, Region):
            from .texture_regions import inspect

            values["image_sha256"] = inspect(data, binding.mesh, binding.primitive)[0]
        refreshed.append(binding.model_copy(update=values))
    return refreshed


def annotate_program(data, program, bindings):
    """Keep full-track phase metadata in sync when every phase has an exact binding."""
    doc, blob = _unpack_glb(data)
    doc["asset"].setdefault("extras", {})["revision"] = program.revision
    if program.phases:
        expected, duration = program.motion_phases()
        intervals = {b.phase: b for b in bindings if isinstance(b, Interval)}
        if (
            set(intervals) == {p.name for p in expected}
            and len({b.clip for b in intervals.values()}) == 1
        ):
            name = next(iter(intervals.values())).clip
            clip = _read(data, name)
            if (
                abs(float(clip.grid[0])) < 1e-6
                and abs(float(clip.grid[-1]) - duration) < 1e-5
                and all(
                    abs(intervals[p.name].start_s - p.start_fraction * duration) < 1e-5
                    and abs(intervals[p.name].end_s - p.end_fraction * duration) < 1e-5
                    for p in expected
                )
            ):
                extras = doc["animations"][clip.index].setdefault("extras", {})
                extras["program_revision"] = program.revision
                extras["motion_phases"] = [p.model_dump(mode="json") for p in expected]
    return _pack_glb(doc, blob)
