"""Execute the reference-based humanoid experiment as one reproducible application path."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from ..articulation.dof import audit_dof, project_rotations
from .clips import split
from .cloth_export import bake_cape
from .pose_fit import fit_pose
from .hand_fit import align_grip_hand, fit_grip
from .props import attach_prop
from .native_surface import normalize_native
from .reference_review import inspect_reference
from .rigid_shapes import PROP_HEIGHT_FRACTIONS, make_prop
from .skin_import import bind_skin
from .transfer import append_motion, audit_body_tracks


def _save(path, value):
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(
            json.dumps(value, indent=2, allow_nan=False, default=str), encoding="utf-8"
        )


def _skin_checkpoint(surface, rig, rig_sha, method, iterations, reuse):
    """Reuse only the pre-animation skin of exactly the same fitted surface."""
    from .timing import _unpack_glb
    from .transfer import _binding

    if reuse is None:
        data, report = bind_skin(surface, rig, method=method, smoothing_iterations=iterations)
        report.update(rig_sha256=rig_sha, requested_iterations=iterations, bind_version=1)
        return data, report
    report = json.loads((reuse / "skin.json").read_text(encoding="utf-8"))
    data = (reuse / "skinned.glb").read_bytes()
    if (report.get("bind_version") != 1
            or report.get("source_sha256") != hashlib.sha256(surface).hexdigest()
            or report.get("rig_sha256") != rig_sha
            or report.get("sha256") != hashlib.sha256(data).hexdigest()
            or report.get("weight_method") != method or report.get("requested_iterations") != iterations):
        raise ValueError("stale skin checkpoint, rebuild without --reuse-skin")
    doc, blob = _unpack_glb(data)
    if doc.get("animations") or not blob.startswith(_unpack_glb(surface)[1]):
        raise ValueError("cached skin is not the original pre-animation binding")
    _binding(doc, blob, rig)
    return data, dict(report, reused_from=str(reuse))


def _support_errors(program, ground, contacts):
    """Inspect both supporting boots, including samples between exported keys."""
    errors = []
    jumps = {item["phase"]: item for item in ground.get("jumps", [])}
    for phase in program.phases:
        if phase.action == "jump":
            jump = jumps.get(phase.id)
            if not jump or not jump["landed"] or jump["airborne_s"] < .2 / phase.rate:
                errors.append(f"{phase.id} lacks a supported takeoff, flight or landing")
    if contacts is not None:
        values = contacts.get("delivery_subframes")
        if values and (values["max_slip_m"] > .003 or values["max_clearance_error_m"] > .003):
            errors.append("unsteady planted foot, inspect walk-contacts.json")
        if not values and any(p.action in {"walk", "swing", "jump"} for p in program.phases):
            errors.append("no verified support windows for this sequence")
    return errors


def build_rigged(program, source, output, *, stop_after="full", cast_path=None):
    """Run the same physical and delivery checks on an already skinned actor."""
    return build_reference(
        program, source, None, None, output, from_rig=True, stop_after=stop_after, cast_path=cast_path,
    )


def build_reference(
    program,
    source,
    image_path: Path | None,
    landmarks_path: Path | None,
    output: Path,
    *,
    from_rig=False,
    cast_path=None,
    height=1.8,
    front_axis=None,
    up_axis=None,
    weight_method="volume-taper",
    provenance=None,
    back_image=None,
    right_image=None,
    left_image=None,
    fit_views=None,
    face_detail=False,
    blend_seams=False,
    fit_fingers=False,
    refine=None,
    stop_after="full",
    reuse_skin=None,
    smoothing_iterations=None,
    plant_walk=True,
    floor_subsamples=2,
    cape_surface_collision=True,
    correct_strain=False,
    workspace=None,
    project_id=None,
):
    """Build from a reconstruction and registered construction image through engine packages."""
    started = perf_counter()
    if cast_path and program.motion is None:
        raise ValueError("cast path screening requires a weapon score")
    if stop_after not in {"fit", "skin", "hands", "motion", "full"}:
        raise ValueError("unknown reference checkpoint")
    if stop_after == "hands" and not fit_fingers:
        raise ValueError("the hands checkpoint needs --fit-fingers")
    if program.reference_sha256 and program.reference_sha256 != hashlib.sha256(source).hexdigest():
        raise ValueError("program references a different input reconstruction")
    roots = [p for p in program.parts if p.parent is None]
    if len(roots) != 1 or roots[0].kind != "skin" or not program.phases:
        raise ValueError(
            "reference build currently needs an authored humanoid and its performance"
        )
    props = [p for p in program.parts if p.kind == "rigid_held"]
    if fit_fingers and from_rig:
        raise ValueError("finger fitting requires a reconstructed body")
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
    from .controls import check_backend, orient_joints
    check_backend(program, "reference")
    from .locomotion import coordinated, coordinate_body
    if (program.tracks or coordinated(program)) and not plant_walk:
        raise ValueError("physical tracks require foot support")
    if program.motion is not None:
        from .motion_score import resolve_beats

        resolve_beats(program)
        if not plant_walk:
            raise ValueError("weapon scores require foot support")
    output.mkdir(parents=True, exist_ok=False)
    _save(output / "program.json", program.model_dump(mode="json"))
    if from_rig:
        from .bind_review import inspect_bind
        from .cape_collision import _body_triangles
        from .humanoid_import import canonicalize

        rig, skinned, binding = canonicalize(source)
        height = float(np.ptp(_body_triangles(skinned, rig)[0][:, 2]))
        review = inspect_bind(source, skinned, output / "review")
        _save(output / "review" / "review.json", review)
        _save(output / "rig.json", rig.model_dump(mode="json"))
        _save(output / "fit.json", binding)
    else:
        points = json.loads(landmarks_path.read_text(encoding="utf-8-sig"))
        if not points.get("image_sha256"):
            raise ValueError("pose observations must identify the exact construction image")
        review = inspect_reference(
            source, image_path, output / "review", points=points,
            front_axis=front_axis, up_axis=up_axis, provenance=provenance,
            protected=roots[0].protect, back_image=back_image, refine=refine,
            right_image=right_image, left_image=left_image, fit_views=fit_views, face_detail=face_detail,
            blend_seams=blend_seams,
        )
    elapsed = {}

    def checkpoint(stage, blockers=()):
        elapsed[stage] = round(perf_counter() - started, 3)
        receipt = {
            "status": "blocked" if blockers else "unreviewed",
            "stage": stage, "cumulative_seconds": elapsed,
            "revision": program.revision, "source_sha256": review["raw"]["sha256"],
            "image_sha256": review["image_sha256"], "comparison": review["comparison"],
            "blockers": list(blockers), "visual_approval": False,
        }
        _save(output / "checkpoint.json", receipt)
        return receipt

    checkpoint("appearance", review["blockers"])
    if review["blockers"]:
        return review
    if not from_rig:
        native = source
        if review["repairs"]:
            native = (output / "review" / "refined.glb").read_bytes()
            if hashlib.sha256(native).hexdigest() != review["projected"]["sha256"]:
                raise ValueError("refined texture changed after inspection")
        surface, projection = normalize_native(native, review["front_axis"], review["up_axis"], height)
        _save(output / "surface.glb", surface)
        _save(output / "projection.json", projection)
        image_bytes = image_path.read_bytes()
        if hashlib.sha256(image_bytes).hexdigest() != review["image_sha256"]:
            raise ValueError("construction image changed after inspection")
        with Image.open(io.BytesIO(image_bytes)) as image:
            rig, fit = fit_pose(surface, image, points["pose"], points["pose_world"])
            _save(output / "rig.json", rig.model_dump(mode="json"))
            _save(output / "fit.json", fit)
    state = checkpoint("fit")
    if stop_after == "fit":
        return state
    rig_sha = hashlib.sha256((output / "rig.json").read_bytes()).hexdigest()
    if not from_rig:
        skinned, binding = _skin_checkpoint(
            surface, rig, rig_sha, weight_method, smoothing_iterations, reuse_skin
        )
    _save(output / "skinned.glb", skinned)
    _save(output / "skin.json", binding)
    state = checkpoint("skin")
    if stop_after == "skin":
        return state
    from forge_motion.authored import compile_performance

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
    from .retarget import bound_program

    bound = bound_program(program)
    _save(output / "bound-program.json", bound.model_dump(mode="json"))
    result = compile_performance(
        rig,
        character,
        bound.model_dump(),
        bound.performance(rig_sha).model_dump(),
        rig_sha256=rig_sha,
    )
    result["source_revision"] = program.revision
    clip = result.pop("clip")
    _save(output / "motion.json", result)
    if clip is None:
        raise ValueError(
            "authored motion source or playback checks failed; inspect motion.json"
        )
    from .ground_skin import ground_skin
    from .jump_pose import condition_jumps

    clip = condition_jumps(clip, program)
    donor_dof = audit_dof(rig, clip)
    clip = coordinate_body(program, rig, clip)
    if not props:
        from .hand_fit import align_free_hands

        clip, hands = align_free_hands(skinned, rig, clip)
        if fit_fingers:
            from .grasp import fit_unoccupied

            for socket in hands:
                skinned, hands[socket]["fit"] = fit_unoccupied(skinned, rig, socket)
        _save(output / "free-hands.json", hands)
    for prop in props:
        from .grasp import close_grip_hand

        try:
            clip, alignment = align_grip_hand(skinned, rig, clip, prop.socket, program=program)
            if program.motion is not None:
                clip.save(output / "score-base.npz")
            skinned, clip, closure = close_grip_hand(skinned, rig, clip, prop, program, anatomical=fit_fingers)
        except ValueError as exc:
            return checkpoint("grasp", [str(exc)])
        alignment.update(closure)
        _save(output / "grip-hand.json", alignment)
        if closure["finger_branches"] < 3 or closure["finger_closure"] == "unverified":
            return checkpoint("grasp", ["no verified finger separation and curl, inspect grip-hand.json"])
        _save(output / "grasped.glb", skinned)
        if program.motion is not None:
            from ..articulation.motion import clip_world
            from .weapon_trace import measure
            from .weapon_weights import refine_weapon_weights

            frame = closure["grip_frame"]
            early = measure(program, rig, clip_world(rig, clip), np.arange(clip.frames)/clip.fps,
                            np.asarray(frame["offset_m"]), np.asarray(frame["shaft"]),
                            height * PROP_HEIGHT_FRACTIONS[prop.shape])
            early["evidence"] = "arm rehearsal with nominal prop length before support and export"
            if cast_path:
                from .cast import screen_path

                early["cast_checks"] = screen_path(cast_path, program.asset, early)
                early["reasons"].extend(
                    f"{program.asset} exceeds {check['metric']} in rehearsal"
                    for check in early["cast_checks"] if not check["passed"]
                )
            _save(output / "score-preview.json", early)
            if early["reasons"]:
                return checkpoint("weapon-path", early["reasons"])
            if not from_rig:
                skinned, weights = refine_weapon_weights(
                    skinned, rig, prop.socket, clip=clip, preserve_volume=coordinated(program)
                )
                _save(output / "weapon-weights.json", weights)

    clip = orient_joints(program, rig, clip)
    from .shell import inspect_shell

    try:
        skinned, shell = inspect_shell(
            skinned, rig, closed="closed_helmet" in roots[0].protect,
            torso="closed_torso" in roots[0].protect,
            articulated=program.motion is not None,
        )
    except ValueError as exc:
        return checkpoint("shell", [str(exc)])
    _save(output / "shell.json", shell)
    if shell["liners"]:
        _save(output / "lined.glb", skinned)
    contact_report = None
    if plant_walk:
        from .walk_contact import plant_walk as solve_walk

        try:
            clip, contact_report = solve_walk(skinned, rig, clip, program)
        except ValueError as exc:
            return checkpoint("support", [str(exc)])
    # Interpolation and support IK can move joints beyond their local
    # limits. Project before floor/contact checks, then test subframes too.
    before = audit_dof(rig, clip)
    clip = project_rotations(rig, clip)
    clip, ground = ground_skin(skinned, rig, clip, program, subsamples=floor_subsamples,
                               constrain=project_rotations)
    _save(output / "ground.json", ground)
    delivered = audit_dof(rig, clip)
    interpolated = audit_dof(rig, clip.resampled(2*clip.fps))
    _save(output / "dof.json", dict(donor=donor_dof, before_projection=before,
                                    delivered=delivered, interpolated=interpolated))
    if not delivered["passed"] or not interpolated["passed"]:
        return checkpoint("motion", delivered["issues"] + interpolated["issues"])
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
    failed = [item["phase"] for item in checks if not item["pass"]]
    errors = [f"failed motion exam: {phase}" for phase in failed]
    errors.extend(_support_errors(program, ground, contact_report))
    if coordinated(program):
        from .locomotion import audit_walk

        gait_report = audit_walk(program, rig, clip)
        _save(output / "locomotion.json", gait_report)
        errors.extend(gait_report["issues"])
    if errors:
        return checkpoint("motion", errors)
    if fit_fingers:
        from .hand_contact import verify

        hand_audit = verify(program, skinned, rig=rig, clip=clip)
        _save(output / "hand-contact.json", hand_audit)
        if hand_audit["blockers"]:
            return checkpoint("hands", hand_audit["blockers"])
        if stop_after == "hands":
            diagnostic, _ = append_motion(program, skinned, rig, clip, reconstruction=source)
            for prop in props:
                donor = make_prop(prop.shape, height * PROP_HEIGHT_FRACTIONS[prop.shape])
                try:
                    offset, rotation, fit_report = fit_grip(program, diagnostic, prop, donor=donor)
                except ValueError as exc:
                    return checkpoint("hands", [str(exc)])
                diagnostic, _ = attach_prop(program, diagnostic, donor, prop.id, offset=offset, rotation=rotation)
                _save(output / "preview-grip.json", fit_report)
            _save(output / "hands-preview.glb", diagnostic)
            return checkpoint("hands")
    checkpoint("motion")
    asset, performance = append_motion(program, skinned, rig, clip, reconstruction=source)
    from .skin_strain import correct_skin_strain, screen_strain

    strain = deformation = None
    if correct_strain == "needed":
        initial = screen_strain(asset, rig, clip, program)
        _save(output / "initial-deformation.json", initial)
        if not initial["blocked"]:
            deformation = initial
    if correct_strain and deformation is None:
        asset, strain = correct_skin_strain(asset, rig, clip, program)
        _save(output / "strain.json", strain)
        if not strain["accepted_for_preview"]:
            return checkpoint("strain", ["body correction rejected"])
    _save(output / "animated.glb", asset)
    _save(output / "animation.json", performance)
    if deformation is None:
        deformation = screen_strain(asset, rig, clip, program)
    _save(output / "deformation.json", deformation)
    if deformation["blocked"]:
        return checkpoint("deformation", ["excessive body edge stretch, inspect deformation.json"])
    if stop_after == "motion":
        return checkpoint("motion")
    attached = []
    for prop in props:
        donor = make_prop(prop.shape, height * PROP_HEIGHT_FRACTIONS[prop.shape])
        _save(output / f"{prop.id}-donor.glb", donor)
        try:
            offset, rotation, fit_report = fit_grip(program, asset, prop, donor=donor)
        except ValueError as exc:
            return checkpoint("grasp", [str(exc)])
        asset, report = attach_prop(
            program, asset, donor, prop.id, offset=offset, rotation=rotation
        )
        report["grip_fit"] = fit_report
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
    if any(r.get("surface_collision") and not r["surface_collision"]["accepted_for_preview"]
           for r in cloth_reports):
        return checkpoint("cloth", ["cloth correction rejected"])
    if program.motion is not None:
        from .weapon_trace import read_path

        path = read_path(program, asset, dense=True)
        _save(output / "weapon-path.json", path)
        if path["reasons"]:
            return checkpoint("weapon-path", path["reasons"])
    if fit_fingers:
        final_hands = verify(program, asset)
        _save(output / "hand-delivery.json", final_hands)
        if final_hands["blockers"]:
            return checkpoint("hands", final_hands["blockers"])
    from .timing import _read

    exported = audit_body_tracks(_read(asset, program.asset), rig)
    _save(output / "exported-dof.json", exported)
    if not exported["passed"]:
        return checkpoint("motion", exported["issues"])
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
        "input_kind": review.get("input_kind", "reconstruction"),
        "status": "unreviewed reference build",
        "visual_approval": False,
        "comparison": review["comparison"],
        "cumulative_seconds": checkpoint("full")["cumulative_seconds"],
        "revision": program.revision,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "image_sha256": review["image_sha256"],
        "asset_sha256": hashlib.sha256(asset).hexdigest(),
        "bones": len(rig.joints),
        "seconds": performance["duration_seconds"],
        "floor": ground,
        "shell": shell,
        "skin_strain": strain,
        "deformation": deformation,
        "walk_contacts": contact_report,
        **({"locomotion": gait_report} if coordinated(program) else {}),
        "delivered_motion_checks": checks,
        "joint_dof": delivered,
        "attachments": attached,
        "cloth": cloth_reports,
        "project_id": project_id if project else None,
        "engine_import": "pending",
    }
    if program.motion is not None:
        from .retarget import fingerprint

        report["movement_sha256"] = fingerprint(program)
    _save(output / "build.json", report)
    return report
