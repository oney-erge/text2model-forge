"""Experimental Forge authoring commands. These commands cannot create or approve Studio runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _reference_options(parser):
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path, help="static GLB, requires --image")
    inputs.add_argument("--studio-run", type=Path, help="read a verified local D1 and D2 pair")
    parser.add_argument("--iteration", type=int, help="D2 iteration in the Studio run")
    parser.add_argument("--image", type=Path, help="isolated front RGBA construction image")
    parser.add_argument("--back-image", type=Path, help="registered rear RGBA reference")
    parser.add_argument("--refine", choices=("front", "back", "both"),
                        help="try a bounded detail pass on a native Y-up, +Z-front material")
    parser.add_argument("--front-axis", help="default +z for native, +x for TripoSR")
    parser.add_argument("--up-axis", help="default +y for native, +z for TripoSR")
    parser.add_argument("--out", type=Path, required=True)


def _reference_source(args):
    if args.studio_run:
        from .local_construction import cached_studio_source

        if args.image:
            raise ValueError("Studio replay uses its own verified image")
        evidence = cached_studio_source(args.studio_run, iteration=args.iteration)
        return Path(evidence["source_path"]).read_bytes(), Path(evidence["image_path"]), evidence
    if args.iteration is not None or not args.image:
        raise ValueError("--source needs --image and cannot use --iteration")
    return args.source.read_bytes(), args.image, None


def register(subparsers) -> None:
    group = subparsers.add_parser("program", help="author, inspect and preview experimental .forge programs")
    verbs = group.add_subparsers(dest="verb", required=True)
    cast = verbs.add_parser("cast", help="compile one score for a cast and check recorded takes")
    cast.add_argument("script", type=Path)
    cast.add_argument("--score", type=Path, required=True)
    cast.add_argument("--out", type=Path, required=True)
    cast.add_argument("--take", action="append", nargs=4, default=[],
                      metavar=("ACTOR", "BUILD", "REVIEW", "UNITY"))
    retarget = verbs.add_parser("retarget", help="transfer a weapon score to a different humanoid program")
    retarget.add_argument("score", type=Path, help="source program with a motion declaration")
    retarget.add_argument("target", type=Path, help="target actor with compatible held weapon")
    retarget.add_argument("--out", type=Path, required=True, help="new editable .forge file")
    transfer = verbs.add_parser("transfer", help="append a calculated winged performance to a verified skinned GLB")
    transfer.add_argument("program", type=Path)
    transfer.add_argument("--source", type=Path, required=True)
    transfer.add_argument("--rig", type=Path, help="optional aligned rig specification; otherwise infer named roles from GLB")
    transfer.add_argument("--out", type=Path, required=True)
    append = verbs.add_parser("append-motion", help="attach a verified-clock motion to an aligned existing skin")
    append.add_argument("program", type=Path)
    append.add_argument("--source", type=Path, required=True)
    append.add_argument("--rig", type=Path, required=True)
    append.add_argument("--motion", type=Path, required=True, help="MotionClip NPZ")
    append.add_argument("--out", type=Path, required=True)
    construct = verbs.add_parser("construct", help="prepare one unarmed body image with local Z-Image Turbo")
    construct.add_argument("program", type=Path)
    construct.add_argument("--seed", type=int, default=42)
    construct.add_argument("--comfy-url", help="numeric loopback ComfyUI endpoint, default from local settings")
    construct.add_argument("--dry-run", action="store_true", help="write the local request without submitting it")
    construct.add_argument("--out", type=Path, required=True)
    audit = verbs.add_parser("inspect-reference", help="compare actual GLB views before rigging on CPU")
    _reference_options(audit)
    audit.add_argument("--projected", type=Path, help="compare a painted Y-up static export as well")
    audit.add_argument("--landmarks", type=Path, help="pose_landmarks.py receipt from this image")
    playback = verbs.add_parser("review-build", help="check the exported GLB and render a CPU Blender review board")
    playback.add_argument("build", type=Path, help="completed build-reference output folder")
    playback.add_argument("--blender", type=Path)
    playback.add_argument("--dense", action="store_true", help="remeasure the exported skin in Blender at 240 Hz")
    playback.add_argument("--out", type=Path, required=True)
    projection = verbs.add_parser("project-reference", help="normalize native PBR or project a vertex-color draft")
    projection.add_argument("source", type=Path)
    projection.add_argument("image", type=Path)
    projection.add_argument("--front-axis")
    projection.add_argument("--up-axis")
    projection.add_argument("--height", type=float, default=1.8)
    projection.add_argument("--landmarks", type=Path, help="named pixel coordinates from the reference image")
    projection.add_argument("--atlas", type=int, choices=(512,1024,2048,4096), help="bake one UV atlas with xatlas installed")
    projection.add_argument("--before", type=Path)
    projection.add_argument("--after", type=Path)
    projection.add_argument("--out", type=Path, required=True)
    fit = verbs.add_parser("fit-pose", help="fit an aligned humanoid rig from registered 2D and 3D pose landmarks")
    fit.add_argument("source", type=Path)
    fit.add_argument("image", type=Path)
    fit.add_argument("landmarks", type=Path, help="JSON with pose and pose_world landmark arrays")
    fit.add_argument("--out", type=Path, required=True)
    skin = verbs.add_parser("bind-skin", help="bind an existing static GLB to a fitted aligned rig")
    skin.add_argument("source", type=Path)
    skin.add_argument("rig", type=Path)
    skin.add_argument("--method", choices=("volume", "proximity"), default="volume")
    skin.add_argument("--out", type=Path, required=True)
    attach = verbs.add_parser("attach-prop", help="attach a normalized rigid donor to an authored joint socket")
    attach.add_argument("program", type=Path)
    attach.add_argument("--source", type=Path, required=True)
    attach.add_argument("--donor", type=Path, required=True)
    attach.add_argument("--part", required=True)
    attach.add_argument("--offset", nargs=3, type=float, default=(0., 0., 0.))
    attach.add_argument("--scale", type=float, default=1.)
    attach.add_argument("--upright-phase", help="optimize the prop's shaft direction during a named phase")
    attach.add_argument("--rig", type=Path)
    attach.add_argument("--motion", type=Path)
    attach.add_argument("--out", type=Path, required=True)
    rigid = verbs.add_parser("rigid-prop", help="build a parameterized static rigid prop with a grip origin")
    rigid.add_argument("kind", choices=("staff", "mace"))
    rigid.add_argument("--length", type=float, required=True)
    rigid.add_argument("--out", type=Path, required=True)
    cape = verbs.add_parser("bake-cape", help="simulate and bake a separate cloth cape onto an authored animation")
    cape.add_argument("program", type=Path)
    cape.add_argument("--source", type=Path, required=True)
    cape.add_argument("--rig", type=Path, required=True)
    cape.add_argument("--motion", type=Path, required=True)
    cape.add_argument("--part", required=True)
    cape.add_argument("--surface-collision", action="store_true")
    cape.add_argument("--out", type=Path, required=True)
    strain = verbs.add_parser("correct-strain", help="bake measured pose-specific skin corrections")
    strain.add_argument("program", type=Path)
    strain.add_argument("--source", type=Path, required=True)
    strain.add_argument("--rig", type=Path, required=True)
    strain.add_argument("--motion", type=Path, required=True)
    strain.add_argument("--out", type=Path, required=True)
    curves = verbs.add_parser("curves", help="inspect physical targets or solve for a cruise distance or flap count")
    curves.add_argument("program", type=Path)
    curves.add_argument("--samples", type=int, default=9)
    curves.add_argument("--total", nargs=4, metavar=("PHASE", "PART", "CHANNEL", "TOTAL"))
    curves.add_argument("--emit", type=Path, help="save editable source in a new file")
    score = verbs.add_parser("score-motion", help="expand beats, rehearse edits or measure a GLB against a score")
    score.add_argument("program", type=Path)
    evidence = score.add_mutually_exclusive_group()
    evidence.add_argument("--against", type=Path, help="read the actual hand and weapon from this GLB")
    evidence.add_argument("--rehearse", type=Path, help="reuse a scored build's base pose for rapid beat edits")
    score.add_argument("--emit", type=Path, help="write the complete editable beat lines into a new file")
    fit = score.add_mutually_exclusive_group()
    fit.add_argument("--sweep", nargs="+", metavar="ARG",
                     help="rank PHASE CHANNEL FRACTION[,FRACTION] VALUE [VALUE ...] on the cached arm")
    fit.add_argument("--fit-pitch", nargs=3, metavar=("PHASE", "BEAT", "DEGREES"),
                       help="rehearse a one-number edit to reach an elevation above horizontal")
    rigged = verbs.add_parser("build-rigged", help="apply a performance to a skinned humanoid GLB")
    rigged.add_argument("program", type=Path)
    rigged.add_argument("--source", type=Path, required=True)
    rigged.add_argument("--out", type=Path, required=True)
    rigged.add_argument("--stop-after", choices=("fit", "skin", "motion", "full"), default="full")
    reference = verbs.add_parser("build-reference", help="build a measured humanoid from a construction image and its reconstruction")
    reference.add_argument("program", type=Path)
    _reference_options(reference)
    reference.add_argument("--landmarks", type=Path, required=True)
    reference.add_argument("--stop-after", choices=("fit", "skin", "motion", "full"), default="full")
    reference.add_argument("--reuse-skin", type=Path, help="reuse matching bind weights from a previous build directory")
    reference.add_argument("--height", type=float, default=1.8)
    reference.add_argument("--weights", choices=("volume", "volume-smooth", "volume-taper", "proximity"), default="volume-taper")
    reference.add_argument("--skin-smoothing-iterations", type=int, help="surface weight diffusion iterations, from 1 to 512")
    reference.add_argument("--plant-walk", action=argparse.BooleanOptionalAction, default=True,
                           help="solve observed skinned sole contacts during walks")
    reference.add_argument("--floor-subsamples", type=int, choices=(1, 2, 4), default=2)
    reference.add_argument("--cape-surface-collision", action=argparse.BooleanOptionalAction, default=True)
    reference.add_argument("--correct-strain", action="store_true")
    reference.add_argument("--review-blender", type=Path,
                           help="review all actions in this Blender executable after the full build")
    reference.add_argument("--workspace", type=Path)
    reference.add_argument("--id")
    clips = verbs.add_parser("clips", help="append separate callable phases to an authored animation")
    clips.add_argument("program", type=Path)
    clips.add_argument("--source", type=Path, required=True)
    clips.add_argument("--clip", required=True)
    clips.add_argument("--root")
    clips.add_argument("--horizontal-axes", choices=("xz", "xy"), default="xz")
    clips.add_argument("--in-place", action="store_true")
    clips.add_argument("--out", type=Path, required=True)
    project = verbs.add_parser("project", help="store editable previews and revision history in a Studio workspace")
    project.add_argument("--workspace", type=Path, required=True)
    project.add_argument("--id", required=True)
    operations = project.add_subparsers(dest="operation", required=True)
    create = operations.add_parser("create")
    create.add_argument("program", type=Path)
    create.add_argument("--backend", choices=("blockout", "armour", "flight"), default="blockout")
    create.add_argument("--studio-run", help="retain the full D0 specification from a matching Studio run")
    imported = operations.add_parser("import")
    imported.add_argument("program", type=Path)
    imported.add_argument("source", type=Path)
    imported.add_argument("binding", type=Path)
    automatic = operations.add_parser("import-auto", help="discover editable parts and intervals on an existing GLB")
    automatic.add_argument("program", type=Path)
    automatic.add_argument("source", type=Path)
    automatic.add_argument("--studio-run", help="retain D0 and verify the GLB is a D9/D10 artifact of this run")
    operations.add_parser("show")
    edit = operations.add_parser("edit")
    edit.add_argument("patch", type=Path)
    ask_project = operations.add_parser("ask")
    ask_project.add_argument("request")
    select = operations.add_parser("select")
    select.add_argument("revision")
    undo = operations.add_parser("undo")
    redo = operations.add_parser("redo")
    export = operations.add_parser("export")
    export.add_argument("--out", type=Path, required=True)
    speed = operations.add_parser("speed", help="optimize a bound walking interval against a target speed")
    speed.add_argument("target", type=float)
    speed.add_argument("--phase", help="phase ID if more than one interval is bound")
    repair = operations.add_parser("repair-color", help="ask the local vision model to repair an identified material color")
    repair.add_argument("part")
    repair.add_argument("color")
    repair.add_argument("--render", type=Path, required=True)
    repair.add_argument("--endpoint", help="optional loopback structured-model endpoint")
    repair.add_argument("--model")
    replace = operations.add_parser("replace", help="replace a bound rigid prop with a socket-ready donor asset")
    replace.add_argument("patch", type=Path)
    replace.add_argument("--part", required=True)
    replace.add_argument("--donor", type=Path, required=True)
    replace.add_argument("--donor-program", type=Path, required=True)
    for command in (edit, ask_project, select, undo, redo, export, speed, replace, repair):
        command.add_argument("--generation", type=int, required=True)
    verbs.add_parser("schema", help="show the program, agent, patch and binding schemas")
    source = verbs.add_parser("from-spec", help="import the body and rigid equipment from a complete D0 spec")
    source.add_argument("spec", type=Path)
    source.add_argument("--out", type=Path, required=True)
    draft = verbs.add_parser("draft", help="request an initial program from the configured local model")
    draft.add_argument("request")
    kit = draft.add_mutually_exclusive_group()
    kit.add_argument("--blockout", action="store_true", help="request executable boxes and optional X hinges")
    kit.add_argument("--armour", action="store_true", help="draft a plate-armoured biped")
    draft.add_argument("--out", type=Path, required=True)
    for verb, description in (
        ("compile", "compile intent and optional bound rig"),
        ("edit", "preview one atomic patch"),
        ("ask", "ask the configured local model for a patch"),
        ("check", "compare a saved D7 director request"),
        ("preview", "build a static or hinged box preview"),
        ("execute", "apply one verified material or rate edit, or search for a walking speed"),
    ):
        command = verbs.add_parser(verb, help=description)
        command.add_argument("program", type=Path)
        if verb == "compile":
            command.add_argument("--rig", type=Path, help="ArticulationSpec JSON with matching joint IDs")
        if verb == "edit":
            command.add_argument("patch", type=Path)
            command.add_argument("--out", type=Path, help="write a new JSON program")
        if verb == "ask":
            command.add_argument("request")
            command.add_argument("--armour", action="store_true", help="limit the model to executable kit operations")
            command.add_argument("--out", type=Path, help="write the proposed patch")
        if verb == "check":
            command.add_argument("motion", type=Path)
            command.add_argument("--request", default="request_1")
        if verb == "execute":
            command.add_argument("source", type=Path)
            command.add_argument("binding", type=Path)
            choose = command.add_mutually_exclusive_group(required=True)
            choose.add_argument("--patch", type=Path)
            choose.add_argument("--speed", type=float, help="target mean +Z joint speed, m/s")
        if verb == "preview":
            kits = command.add_mutually_exclusive_group()
            kits.add_argument("--flight", action="store_true", help="animate the experimental winged quadruped")
            kits.add_argument("--flight-base", type=Path, metavar="REST_GLB", help="reuse a referenced flight rest GLB")
            kits.add_argument("--armour", action="store_true", help="build with the armoured biped kit")
            kits.add_argument("--robed", type=Path, metavar="HEAD_DATA", help="build a robed adult with a pinned head mesh")
        if verb in ("preview", "execute"):
            command.add_argument("--out", type=Path, required=True, help="new GLB preview")


def _write(path: Path, data: bytes):
    with path.open("xb") as stream:
        stream.write(data)


def _model():
    from urllib.parse import urlsplit

    from ..localdeploy import LocalDeployStructuredClient
    from ..settings import resolve_settings

    settings = resolve_settings(profile="simple")
    url = settings.get("studio.localdeploy_url")
    if not url or urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("program requires a loopback model endpoint")
    return LocalDeployStructuredClient(base_url=url), settings.get("studio.model")


def draft_program(request: str, backend: str = "generic"):
    from .program import Draft, Program

    client, model = _model()
    from .blockout import BoxDesign, preview

    rules = (
        "Describe the requested static box or hinged box in metres. A chest with a lid is hinged_box. "
        "Pick sensible sizes if omitted. Give both colors in sRGB #rrggbb. Give the requested steps in "
        "order with seconds and original words. Use 1 second per action if duration is omitted. "
        "Use no steps for static. Use unsupported for other shapes."
        if backend == "blockout"
        else "Draft a version 1 Forge asset. Use one skin or static root with parent and socket null. "
        "Every other part must have a parent ID and socket name. Use ordered phases with original words. "
        "Use null for unspecified box geometry. Never invent evidence."
    )
    from .armour_design import RULES, ArmourDesign

    if backend == "armour":
        rules = RULES
    if backend in ("generic", "flight"):
        from .controls import CHANNELS, backend as track_backend
        target = "flight" if backend == "flight" else "reference"
        spec = {name: data for name, data in CHANNELS.items() if track_backend(name) == target}
        rules += (" Use tracks only for requested physical controls. Each has phase ID, part ID, channel, unit "
                  "and keys [[fraction,value],...] from 0 to 1. Use equal values for constant, zero endpoints "
                  "for zero and matching adjacent endpoints (otherwise zero) for match. For weapon controls "
                  "declare motion with the held part and auto profile. Supported channels " + json.dumps(spec))
    if backend == "flight":
        rules += (" The supported dragon constructor requires part body skin - - drake and "
                  "part wings skin body shoulders membrane, both with hex colors. "
                  "A walk alone is supported, or takeoff, fly, land with optional walks."
                  " All actions target body. Do not represent unimplemented actions by changing their words.")
    doc = client.request(
        model=model,
        response_model=ArmourDesign if backend == "armour" else BoxDesign if backend == "blockout" else Draft,
        messages=[
            {
                "role": "system",
                "content": rules,
            },
            {"role": "user", "content": request},
        ],
        temperature=0,
        max_tokens=4096,
    )
    doc = doc.program(request) if backend in ("blockout", "armour") else Program.model_validate(doc.model_dump())
    if backend == "blockout":
        preview(doc)
    return doc


def _run(args):
    from .program import Patch, Program, Proposal, apply, compile_program
    from .runtime import BINDING, execute
    from .syntax import ask, parse_patch, read

    if args.verb == "cast":
        from .cast import cast

        return cast(args.script, args.score, args.out, args.take)
    if args.verb == "retarget":
        from .retarget import fingerprint, retarget, roles
        from .syntax import expanded_source, parse

        score, target = read(args.score), read(args.target)
        program = retarget(score, target)
        text = expanded_source(program, sparse=True)
        if parse(text) != program:
            raise ValueError("retargeted source did not round-trip")
        report = {
            "status": "retargeted", "evidence": "actor-relative score",
            "source_revision": score.revision, "target_revision": target.revision,
            "revision": program.revision, "movement_sha256": fingerprint(program),
            "roles": {"source": roles(score), "target": roles(target)}, "out": str(args.out),
        }
        _write(args.out, text.encode("utf-8"))
        return report

    if args.verb == "curves":
        from .curves import describe_curves, fit_total
        from .syntax import expanded_source

        program = read(args.program)
        fit = None
        if args.total:
            program, fit = fit_total(program, args.total[:3], float(args.total[3]))
        result = describe_curves(program, args.samples)
        if fit:
            result["fit"] = fit
        if args.emit:
            _write(args.emit, expanded_source(program).encode("utf-8"))
        return result

    if args.verb == "score-motion":
        from .weapon_trace import describe, read_path, rehearse

        program = read(args.program)
        if args.sweep:
            from .weapon_tuning import sweep

            if not args.rehearse or len(args.sweep) < 4:
                raise ValueError("--sweep requires --rehearse and PHASE CHANNEL FRACTIONS VALUE [VALUE ...]")
            phase, channel, times, *values = args.sweep
            program, result = sweep(program, args.rehearse, phase, channel,
                                    list(map(float, times.split(","))), list(map(float, values)))
        elif args.fit_pitch:
            from .weapon_tuning import fit_pitch

            if not args.rehearse:
                raise ValueError("--fit-pitch requires a scored build via --rehearse")
            phase, beat, pitch = args.fit_pitch
            program, result = fit_pitch(program, args.rehearse, phase, beat, float(pitch))
        elif args.against:
            result = read_path(program, args.against.read_bytes())
        elif args.rehearse:
            result = rehearse(program, args.rehearse)
        else:
            result = describe(program)
        if args.emit:
            from .syntax import expanded_source

            _write(args.emit, expanded_source(program).encode("utf-8"))
        return result

    if args.verb == "clips":
        from .clips import split

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        data, receipt = split(read(args.program), args.source.read_bytes(), clip=args.clip, root=args.root,
                              horizontal_axes=args.horizontal_axes, in_place=args.in_place)
        _write(args.out, data)
        return receipt
    if args.verb == "transfer":
        from ..articulation.contracts import ArticulationSpec
        from .transfer import preview

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        rig = ArticulationSpec.model_validate_json(args.rig.read_bytes()) if args.rig else None
        data, receipt = preview(read(args.program), args.source.read_bytes(), rig)
        _write(args.out, data)
        return receipt
    if args.verb == "append-motion":
        from ..articulation.contracts import ArticulationSpec
        from ..articulation.motion import MotionClip
        from .transfer import append_motion

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        data, receipt = append_motion(read(args.program), args.source.read_bytes(),
                                      ArticulationSpec.model_validate_json(args.rig.read_bytes()), MotionClip.load(args.motion))
        _write(args.out, data)
        return receipt
    if args.verb == "review-build":
        from .build_review import review_build

        return review_build(args.build, args.out, blender=args.blender, dense=args.dense)
    if args.verb == "construct":
        from .local_construction import generate_construction

        return generate_construction(read(args.program), args.out, seed=args.seed,
                                     comfy_url=args.comfy_url, dry_run=args.dry_run)
    if args.verb == "inspect-reference":
        from .reference_review import inspect_reference

        source, image, provenance = _reference_source(args)
        points = json.loads(args.landmarks.read_text(encoding="utf-8-sig")) if args.landmarks else None
        return inspect_reference(source, image, args.out, front_axis=args.front_axis, up_axis=args.up_axis,
                                 points=points, provenance=provenance, back_image=args.back_image,
                                 refine=args.refine,
                                 projected=args.projected.read_bytes() if args.projected else None)
    if args.verb == "project-reference":
        from PIL import Image

        from .reference_projection import project_front

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        landmarks = json.loads(args.landmarks.read_text(encoding="utf-8-sig")) if args.landmarks else None
        with Image.open(args.image) as image:
            data, receipt, before, after = project_front(args.source.read_bytes(), image, front_axis=args.front_axis,
                                                          up_axis=args.up_axis, height_m=args.height, landmarks=landmarks,
                                                          atlas_size=args.atlas)
        _write(args.out, data)
        for path, preview_image in ((args.before, before), (args.after, after)):
            if path:
                with path.open("xb") as stream:
                    preview_image.save(stream, format="PNG")
        return receipt
    if args.verb == "fit-pose":
        from PIL import Image

        from .pose_fit import fit_pose

        points = json.loads(args.landmarks.read_text(encoding="utf-8-sig"))
        with Image.open(args.image) as image:
            rig, report = fit_pose(args.source.read_bytes(), image, points["pose"], points["pose_world"])
        _write(args.out, rig.model_dump_json(indent=2).encode())
        return report
    if args.verb == "bind-skin":
        from ..articulation.contracts import ArticulationSpec
        from .skin_import import bind_skin

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        data, receipt = bind_skin(args.source.read_bytes(), ArticulationSpec.model_validate_json(args.rig.read_bytes()), method=args.method)
        _write(args.out, data)
        return receipt
    if args.verb == "attach-prop":
        from .props import attach_prop, upright_grip

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        program = read(args.program)
        rotation = optimization = None
        if args.upright_phase:
            from ..articulation.contracts import ArticulationSpec
            from ..articulation.motion import MotionClip

            if not args.rig or not args.motion:
                raise ValueError("upright grip requires matching rig and motion files")
            rotation, optimization = upright_grip(program, ArticulationSpec.model_validate_json(args.rig.read_bytes()),
                                                   MotionClip.load(args.motion), args.part, args.upright_phase)
        data, receipt = attach_prop(program, args.source.read_bytes(), args.donor.read_bytes(), args.part,
                                    offset=args.offset, scale=args.scale, rotation=rotation)
        _write(args.out, data)
        if optimization:
            receipt["orientation_optimization"] = optimization
        return receipt
    if args.verb == "rigid-prop":
        import hashlib

        from .rigid_shapes import make_prop

        data = make_prop(args.kind, args.length)
        _write(args.out, data)
        return {"shape":args.kind,"length_m":args.length,"sha256":hashlib.sha256(data).hexdigest(),"status":"unreviewed rigid prop"}
    if args.verb == "bake-cape":
        from ..articulation.contracts import ArticulationSpec
        from ..articulation.motion import MotionClip
        from .cloth_export import bake_cape

        data, receipt = bake_cape(read(args.program), args.source.read_bytes(),
                                  ArticulationSpec.model_validate_json(args.rig.read_bytes()), MotionClip.load(args.motion), args.part,
                                  surface_collision=args.surface_collision)
        _write(args.out, data)
        return receipt
    if args.verb == "correct-strain":
        from ..articulation.contracts import ArticulationSpec
        from ..articulation.motion import MotionClip
        from .skin_strain import correct_skin_strain

        data, receipt = correct_skin_strain(args.source.read_bytes(), ArticulationSpec.model_validate_json(args.rig.read_bytes()),
                                            MotionClip.load(args.motion), read(args.program))
        _write(args.out, data)
        return receipt
    if args.verb == "build-rigged":
        from .reference_run import build_rigged

        return build_rigged(read(args.program), args.source.read_bytes(), args.out,
                            stop_after=args.stop_after)
    if args.verb == "build-reference":
        from .reference_run import build_reference

        if bool(args.workspace) != bool(args.id):
            raise ValueError("workspace and project ID must be supplied together")
        source, image, provenance = _reference_source(args)
        if args.review_blender and args.stop_after != "full":
            raise ValueError("playback review requires a full reference build")
        result = build_reference(read(args.program), source, image, args.landmarks, args.out,
                               height=args.height, front_axis=args.front_axis, up_axis=args.up_axis,
                               provenance=provenance, stop_after=args.stop_after, back_image=args.back_image,
                               refine=args.refine, reuse_skin=args.reuse_skin,
                               weight_method=args.weights, smoothing_iterations=args.skin_smoothing_iterations,
                               plant_walk=args.plant_walk, floor_subsamples=args.floor_subsamples,
                               cape_surface_collision=args.cape_surface_collision,
                               correct_strain=args.correct_strain,
                               workspace=args.workspace, project_id=args.id)
        if args.review_blender and result.get("asset_sha256"):
            from .build_review import review_build

            review = review_build(args.out, args.out / "playback", blender=args.review_blender)
            result["playback"] = {k: review[k] for k in ("status", "blockers", "board", "elapsed_seconds")}
            if review["blockers"]:
                result.update(status="blocked", blockers=review["blockers"])
        return result
    if args.verb == "project":
        from .projects import ProgramProject

        project = ProgramProject(args.workspace, args.id)
        if args.operation == "create":
            return project.create(read(args.program), args.backend, args.studio_run)
        if args.operation == "import":
            from pydantic import TypeAdapter

            from .runtime import Binding

            raw = json.loads(args.binding.read_text(encoding="utf-8-sig"))
            binding = TypeAdapter(list[Binding]).validate_python(raw) if isinstance(raw, list) else BINDING.validate_python(raw)
            return project.import_bound(read(args.program), args.source.read_bytes(), binding)
        if args.operation == "import-auto":
            return project.import_auto(read(args.program), args.source.read_bytes(), args.studio_run)
        if args.operation == "show":
            return project.show()
        if args.operation == "edit":
            return project.edit(parse_patch(args.patch.read_text(encoding="utf-8-sig")), args.generation)
        if args.operation == "ask":
            return project.ask(args.request, args.generation)
        if args.operation == "speed":
            return project.optimize_speed(args.target, args.generation, args.phase)
        if args.operation == "repair-color":
            from urllib.parse import urlsplit

            from ..localdeploy import LocalDeployStructuredClient
            from .color_repair import observe, repair

            if args.endpoint:
                if urlsplit(args.endpoint).hostname not in {"127.0.0.1", "localhost", "::1"} or not args.model:
                    raise ValueError("supply a loopback model endpoint and model name")
                client, model = LocalDeployStructuredClient(base_url=args.endpoint), args.model
            else:
                client, model = _model()
            return repair(project,args.part,args.color,args.render,args.generation,lambda im,part,target: observe(client,model,im,part,target))
        if args.operation == "replace":
            return project.replace_prop(parse_patch(args.patch.read_text(encoding="utf-8-sig")), args.donor.read_bytes(),
                                        read(args.donor_program), args.part, args.generation)
        if args.operation in ("undo", "redo"):
            current = project.show()
            destination = current["parent"] if args.operation == "undo" else (
                current["children"][0] if len(current["children"]) == 1 else None
            )
            if destination is None:
                raise ValueError("no unique revision to select; inspect history and use select")
            return project.select(destination, args.generation)
        if args.operation == "select":
            return project.select(args.revision, args.generation)
        return project.export(args.out, args.generation)

    if args.verb == "schema":
        from .controls import CHANNELS
        return {
            "channels": CHANNELS,
            "program": Program.model_json_schema(),
            "proposal": Proposal.model_json_schema(),
            "patch": Patch.model_json_schema(),
            "binding": BINDING.json_schema(),
        }
    if args.verb == "from-spec":
        from ..studio_models import StudioAssetSpec
        from .assembly import from_spec

        doc = from_spec(StudioAssetSpec.model_validate_json(args.spec.read_bytes()))
        _write(args.out, doc.model_dump_json(indent=2).encode())
        return compile_program(doc)
    if args.verb == "draft":
        backend = "armour" if args.armour else "blockout" if args.blockout else "generic"
        doc = draft_program(args.request, backend)
        _write(args.out, doc.model_dump_json(indent=2).encode())
        return compile_program(doc)
    program = read(args.program)
    if args.verb == "compile":
        result = compile_program(program)
        if args.rig:
            if program.tracks:
                raise ValueError("compile without --rig for physical tracks, then use build-reference or preview")
            from ..articulation.contracts import ArticulationSpec
            from ..hashing import sha256_file

            rig = ArticulationSpec.model_validate_json(args.rig.read_bytes())
            # Validate the proposed joint references without replacing the rig's actual part observations.
            ArticulationSpec.model_validate({**rig.model_dump(), "parts": result["parts"]})
            if program.phases:
                result["motion_program"] = program.performance(sha256_file(args.rig)).model_dump(mode="json")
        return result
    if args.verb in ("edit", "ask"):
        if args.verb == "ask":
            if args.armour:
                from .armour_design import ask_kit

                patch = ask_kit(program, args.request, *_model())
            else:
                patch = ask(program, args.request, *_model())
        else:
            patch = parse_patch(args.patch.read_text(encoding="utf-8-sig"))
        child = apply(program, patch)
        if args.out:
            _write(args.out, (patch if args.verb == "ask" else child).model_dump_json(indent=2).encode())
        return {**compile_program(child, program), "patch": patch.model_dump(mode="json")}
    if args.verb == "check":
        from .observe import compare

        data = json.loads(args.motion.read_text(encoding="utf-8-sig"))
        matches = [item for item in data["requests"] if item.get("name") == args.request]
        if len(matches) != 1:
            raise ValueError("expected exactly one request with this name")
        return compare(program, matches[0])
    if args.out.suffix.lower() != ".glb":
        raise ValueError("name a new GLB preview")
    if args.verb == "preview":
        backend = ("flight" if args.flight or args.flight_base else "robed" if args.robed
                   else "armour" if args.armour else "blockout")
        program.require_unscored(backend)
        if args.robed:
            from .robed import build

            data, report = build(program, args.robed)
            _write(args.out, data)
            return report
        if args.flight_base:
            from .flight import preview

            data, report = preview(program, args.flight_base.read_bytes())
            _write(args.out, data)
            return report
        if args.flight:
            from .flight import preview
        elif args.armour:
            from .biped import preview
        else:
            from .blockout import preview

        data, report = preview(program)
    else:
        binding = BINDING.validate_json(args.binding.read_bytes())
        patch = parse_patch(args.patch.read_text(encoding="utf-8-sig")) if args.patch else None
        data, report = execute(program, binding, args.source.read_bytes(), patch=patch, target_m_s=args.speed)
        if report["status"] == "unchanged":
            return report
    _write(args.out, data)
    return report


def run(args: argparse.Namespace) -> int:
    try:
        report = _run(args)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 1 if report.get("status") in {"mismatch", "unknown", "blocked"} else 0
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"program: {exc}", file=sys.stderr)
        return 2
