"""Execute the reference-based humanoid experiment as one reproducible application path."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .clips import split
from .cloth_export import bake_cape
from .pose_fit import fit_pose
from .props import attach_prop, upright_grip
from .reference_projection import project_front
from .rigid_shapes import PROP_HEIGHT_FRACTIONS, make_prop
from .skin_import import bind_skin
from .transfer import append_motion


def _save(path, value):
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(
            json.dumps(value, indent=2, allow_nan=False, default=str), encoding="utf-8"
        )


def _grip_offset(points, fit, image, side):
    indexes = (18, 20, 22) if side == "r" else (17, 19, 21)
    wrist_id = "16" if side == "r" else "15"
    rows, cols = np.where(np.asarray(image.convert("RGBA"))[:, :, 3] >= 128)
    scale = fit["height_m"] / (rows.max() - rows.min())
    palm = np.mean(
        [
            [
                points["pose"][i]["x"] * image.width,
                points["pose"][i]["y"] * image.height,
            ]
            for i in indexes
        ],
        axis=0,
    )
    depth = np.mean([points["pose_world"][i]["z"] for i in indexes])
    grip = np.array(
        [
            (palm[0] - (cols.min() + cols.max()) / 2) * scale,
            depth * fit["world_depth_scale"] + fit["world_depth_offset_m"],
            (rows.max() - palm[1]) * scale,
        ]
    )
    offset = grip - np.asarray(fit["observed"][wrist_id]["point"])
    if np.linalg.norm(offset) > 0.13:
        offset *= 0.13 / np.linalg.norm(offset)
    return tuple(offset)


def build_reference(
    program,
    source,
    image_path: Path,
    landmarks_path: Path,
    output: Path,
    *,
    atlas=2048,
    height=1.8,
    front_axis="+x",
    up_axis="+z",
    weight_method="volume",
    smoothing_iterations=None,
    plant_walk=False,
    floor_subsamples=2,
    cape_surface_collision=False,
    correct_strain=False,
    workspace=None,
    project_id=None,
):
    """Build from a reconstruction and registered construction image through engine packages."""
    from forge_motion.authored import compile_performance

    roots = [p for p in program.parts if p.parent is None]
    if len(roots) != 1 or roots[0].kind != "skin" or not program.phases:
        raise ValueError(
            "reference build currently needs an authored humanoid and its performance"
        )
    props = [p for p in program.parts if p.kind == "rigid_held"]
    cloth = [p for p in program.parts if p.kind == "cloth"]
    other = [
        p.id for p in program.parts if p.parent and p not in props and p not in cloth
    ]
    if (
        other
        or len(props) > 1
        or len(cloth) > 1
        or any(
            p.shape not in PROP_HEIGHT_FRACTIONS or p.socket not in {"hand_l", "hand_r"}
            for p in props
        )
    ):
        raise ValueError(
            f"unsupported reference-build components: {other or 'equipment layout'}"
        )
    output.mkdir(parents=True, exist_ok=False)
    _save(output / "program.json", program.model_dump(mode="json"))
    points = json.loads(landmarks_path.read_text(encoding="utf-8-sig"))
    if (
        points.get("image_sha256")
        and points["image_sha256"]
        != hashlib.sha256(image_path.read_bytes()).hexdigest()
    ):
        raise ValueError("pose observations belong to a different image")
    with Image.open(image_path) as image:
        surface, projection, _, _ = project_front(
            source,
            image,
            front_axis=front_axis,
            up_axis=up_axis,
            height_m=height,
            landmarks=points.get("eye_pixels", {}),
            atlas_size=atlas,
        )
        _save(output / "surface.glb", surface)
        _save(output / "projection.json", projection)
        rig, fit = fit_pose(surface, image, points["pose"], points["pose_world"])
        _save(output / "rig.json", rig.model_dump(mode="json"))
        _save(output / "fit.json", fit)
        offsets = {p.id: _grip_offset(points, fit, image, p.socket[-1]) for p in props}
    skinned, binding = bind_skin(
        surface, rig, method=weight_method, smoothing_iterations=smoothing_iterations
    )
    _save(output / "skinned.glb", skinned)
    _save(output / "skin.json", binding)
    rig_sha = hashlib.sha256((output / "rig.json").read_bytes()).hexdigest()
    character = {
        "equipment": [
            {
                "equipment_id": p.id,
                "category": "weapon",
                "description": p.shape,
                "side": "left" if p.socket.endswith("_l") else "right",
                "rigid": True,
            }
            for p in props
        ]
    }
    result = compile_performance(
        rig,
        character,
        program.model_dump(),
        program.performance(rig_sha).model_dump(),
        rig_sha256=rig_sha,
    )
    clip = result.pop("clip")
    _save(output / "motion.json", result)
    if clip is None:
        raise ValueError(
            "authored motion source or playback checks failed; inspect motion.json"
        )
    from .ground_skin import ground_skin

    contact_report = None
    if plant_walk:
        from .walk_contact import plant_walk as solve_walk

        clip, contact_report = solve_walk(skinned, rig, clip, program)
    clip, ground = ground_skin(skinned, rig, clip, program, subsamples=floor_subsamples)
    _save(output / "ground.json", ground)
    if contact_report is not None and contact_report["windows"]:
        from .walk_contact import measure_walk_contacts

        contact_report["delivery"] = measure_walk_contacts(
            skinned, rig, clip, contact_report["windows"]
        )
        contact_report["delivery_subframes"] = measure_walk_contacts(
            skinned, rig, clip.resampled(clip.fps * 2), contact_report["windows"]
        )
        _save(output / "walk-contacts.json", contact_report)
    from forge_motion.exam_rules import score

    checks = []
    for phase in result["phases"]:
        begin = round(phase["start_s"] * clip.fps)
        end = round(phase["end_s"] * clip.fps)
        verdict = score(
            rig, rig.family, phase["action_source"], clip.subset(begin, end + 1)
        )
        checks.append({"phase": phase["phase"], **verdict})
    _save(output / "delivered-motion-checks.json", checks)
    clip.save(output / "motion.npz")
    asset, performance = append_motion(program, skinned, rig, clip)
    strain = None
    if correct_strain:
        from .skin_strain import correct_skin_strain

        asset, strain = correct_skin_strain(asset, rig, clip, program)
        _save(output / "strain.json", strain)
    _save(output / "animated.glb", asset)
    _save(output / "animation.json", performance)
    attached = []
    for prop in props:
        donor = make_prop(prop.shape, height * PROP_HEIGHT_FRACTIONS[prop.shape])
        _save(output / f"{prop.id}-donor.glb", donor)
        walking = next((s.id for s in program.phases if s.action == "walk"), None)
        rotation = optimization = None
        if prop.shape == "staff" and walking:
            rotation, optimization = upright_grip(program, rig, clip, prop.id, walking)
        asset, report = attach_prop(
            program, asset, donor, prop.id, offset=offsets[prop.id], rotation=rotation
        )
        report["orientation_optimization"] = optimization
        attached.append(report)
    _save(output / "attached.glb", asset)
    _save(output / "attachments.json", attached)
    cloth_reports = []
    for piece in cloth:
        asset, report = bake_cape(
            program,
            asset,
            rig,
            clip,
            piece.id,
            surface_collision=cape_surface_collision,
        )
        cloth_reports.append(report)
    _save(output / "cloth.json", cloth_reports)
    _save(output / "asset.glb", asset)
    root = next(j.joint_id for j in rig.joints if j.parent_id is None)
    for label, in_place in (("actions", False), ("in-place", True)):
        glb, manifest = split(
            program,
            asset,
            clip=program.asset,
            root=root,
            horizontal_axes="xy",
            in_place=in_place,
        )
        if attached:
            manifest.update(
                attachment_part=attached[0]["part"],
                attachment_socket=attached[0]["socket"],
                attachment_offset_m=float(np.linalg.norm(attached[0]["offset_m"])),
            )
        if cloth:
            manifest["cloth_part"] = cloth[0].id
        if strain and strain["accepted_for_preview"]:
            manifest["body_corrective_targets"] = strain["morph_targets"]
        _save(output / f"{label}.glb", glb)
        _save(output / f"{label}.json", manifest)
    project = None
    if workspace is not None and project_id:
        from .projects import ProgramProject

        project = ProgramProject(workspace, project_id).import_auto(program, asset)
        _save(output / "project.json", project)
    report = {
        "status": "unreviewed reference build",
        "revision": program.revision,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "asset_sha256": hashlib.sha256(asset).hexdigest(),
        "bones": len(rig.joints),
        "seconds": performance["duration_seconds"],
        "floor": ground,
        "skin_strain": strain,
        "walk_contacts": contact_report,
        "delivered_motion_checks": checks,
        "attachments": attached,
        "cloth": cloth_reports,
        "project_id": project_id if project else None,
        "engine_import": "pending",
    }
    _save(output / "build.json", report)
    return report
